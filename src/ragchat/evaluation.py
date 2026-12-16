"""Evaluation: retrieval quality, answer quality, faithfulness and abstention.

Metrics (answerable questions unless stated):

``hit@k``        share of questions whose gold page is among the top-k retrieved chunks.
``mrr``          mean reciprocal rank of the first chunk on the gold page (0 if absent).
``answer_acc``   share of answers containing every expected key phrase ("a|b" = either).
``citation_acc`` share of answers that cite at least one chunk from the gold page.
``faithfulness`` share of answer sentences supported by the sources they cite. A sentence is
                 supported when ≥ 80 % of its content words appear in the cited text, or, with
                 ``nli=True``, when an NLI cross-encoder says the sources entail it.
``abstain_acc``  share of *unanswerable* questions answered with "I couldn't find that".
``false_abstain`` share of answerable questions the system wrongly declined.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragchat.pipeline import Answer, RAGPipeline
from ragchat.prompts import NO_ANSWER
from ragchat.text import split_sentences, tokenize


@dataclass(frozen=True)
class QAItem:
    id: str
    question: str
    doc: str | None
    page: int | None
    answer: list[str]

    @property
    def answerable(self) -> bool:
        return self.doc is not None


def load_qa(path: str | Path) -> list[QAItem]:
    items = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            items.append(
                QAItem(
                    d["id"], d["question"], d.get("doc"), d.get("page"), list(d.get("answer", []))
                )
            )
    return items


_CITE_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def answer_matches(answer: str, expected: Sequence[str]) -> bool:
    low = answer.lower()
    return all(any(alt.strip().lower() in low for alt in phrase.split("|")) for phrase in expected)


def lexical_support(sentence: str, evidence: str, threshold: float = 0.8) -> bool:
    terms = set(tokenize(_CITE_RE.sub("", sentence)))
    if not terms:
        return True
    ev = set(tokenize(evidence))
    return len(terms & ev) / len(terms) >= threshold


def faithfulness(answer: Answer, judge: Callable[[str, str], bool] = lexical_support) -> float:
    """Share of answer sentences supported by the contexts they cite (uncited = unsupported)."""
    if not answer.found:
        return 1.0
    sentences = split_sentences(answer.text)
    if not sentences:
        return 1.0
    supported = 0
    for s in sentences:
        cited = [int(n) for m in _CITE_RE.findall(s) for n in re.findall(r"\d+", m)]
        cited = [n for n in cited if 1 <= n <= len(answer.contexts)]
        if not cited:
            continue
        evidence = " ".join(answer.contexts[n - 1].chunk.text for n in cited)
        supported += judge(s, evidence)
    return supported / len(sentences)


class NLIJudge:
    """Entailment judge using an NLI cross-encoder (neural extra)."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small") -> None:
        from sentence_transformers import CrossEncoder

        self.model: Any = CrossEncoder(model_name)
        cfg = self.model.model.config
        self.entail_id = next(i for i, lab in cfg.id2label.items() if "entail" in lab.lower())

    def __call__(self, sentence: str, evidence: str) -> bool:
        logits = self.model.predict([(evidence, _CITE_RE.sub("", sentence))])[0]
        return bool(int(logits.argmax()) == self.entail_id)


@dataclass
class ItemResult:
    id: str
    question: str
    answerable: bool
    gold_rank: int | None
    answer: str
    correct: bool
    cited_gold: bool
    faithfulness: float
    abstained: bool
    latency_s: float


@dataclass
class Report:
    name: str
    metrics: dict[str, float]
    items: list[ItemResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "metrics": self.metrics, "items": [vars(i) for i in self.items]}


def _gold_rank(answer: Answer, item: QAItem) -> int | None:
    for r, rc in enumerate(answer.contexts, start=1):
        if rc.chunk.doc_id == item.doc and item.page in rc.chunk.pages:
            return r
    return None


def evaluate(
    pipeline: RAGPipeline,
    items: Sequence[QAItem],
    name: str = "run",
    k: int = 4,
    judge: Callable[[str, str], bool] = lexical_support,
    answer: bool = True,
) -> Report:
    """Run every question through ``pipeline`` and aggregate the metrics."""
    results: list[ItemResult] = []
    for item in items:
        # Retrieval is scored on the raw top-k (before the relevance filter used for answering).
        t0 = time.perf_counter()
        retrieved = Answer(item.question, "", pipeline.retrieve(item.question, top_k=k), [])
        latency = time.perf_counter() - t0
        gold = _gold_rank(retrieved, item) if item.answerable else None
        if answer:
            t0 = time.perf_counter()
            ans = pipeline.ask(item.question)
            latency = time.perf_counter() - t0
        else:
            ans = retrieved
        cited_gold = item.answerable and any(
            rc.chunk.doc_id == item.doc and item.page in rc.chunk.pages for rc in ans.cited_contexts
        )
        results.append(
            ItemResult(
                id=item.id,
                question=item.question,
                answerable=item.answerable,
                gold_rank=gold,
                answer=ans.text,
                correct=item.answerable and answer_matches(ans.text, item.answer),
                cited_gold=cited_gold,
                faithfulness=faithfulness(ans, judge) if answer else 1.0,
                abstained=ans.text == NO_ANSWER,
                latency_s=latency,
            )
        )
    return Report(name, aggregate(results, k, answer), results)


def aggregate(results: Sequence[ItemResult], k: int = 4, answer: bool = True) -> dict[str, float]:
    ans = [r for r in results if r.answerable]
    una = [r for r in results if not r.answerable]

    def mean(xs: Sequence[float]) -> float:
        return float(statistics.fmean(xs)) if xs else 0.0

    m: dict[str, float] = {
        "n_answerable": float(len(ans)),
        "n_unanswerable": float(len(una)),
        "hit@1": mean([r.gold_rank == 1 for r in ans]),
        f"hit@{k}": mean([r.gold_rank is not None and r.gold_rank <= k for r in ans]),
        "mrr": mean([1.0 / r.gold_rank if r.gold_rank else 0.0 for r in ans]),
    }
    if answer:
        m.update(
            {
                "answer_acc": mean([r.correct for r in ans]),
                "citation_acc": mean([r.cited_gold for r in ans]),
                "faithfulness": mean([r.faithfulness for r in ans if not r.abstained]),
                "false_abstain": mean([r.abstained for r in ans]),
            }
        )
        if una:
            m["abstain_acc"] = mean([r.abstained for r in una])
    m["latency_ms_p50"] = 1000 * float(statistics.median([r.latency_s for r in results]))
    return m


def markdown_table(reports: Sequence[Report], columns: Sequence[str]) -> str:
    head = "| Configuration | " + " | ".join(columns) + " |"
    sep = "|---|" + "|".join("---:" for _ in columns) + "|"
    rows = []
    for r in reports:
        cells = []
        for c in columns:
            v = r.metrics.get(c, float("nan"))
            if v != v:  # NaN: metric does not apply to this set
                cells.append("–")
            else:
                cells.append(f"{v:.1f}" if c.startswith("latency") else f"{v:.2f}")
        rows.append(f"| {r.name} | " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])
