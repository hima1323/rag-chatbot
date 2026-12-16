"""Answer generators.

* :class:`HFGenerator` — any instruction-tuned model from the Hugging Face Hub through
  ``transformers`` (default ``Qwen/Qwen2.5-1.5B-Instruct``; runs on a laptop GPU, or on CPU
  slowly). Needs the ``neural`` extra.
* :class:`OllamaGenerator` — a model served locally by `Ollama <https://ollama.com>`_
  (for example ``llama3.2:3b``) over its HTTP API on ``localhost``. No Python extras.
* :class:`ExtractiveGenerator` — the offline fallback. It does not write new text; it picks
  the source sentences that best answer the question and cites them. It can never state
  something that is not in the documents, which makes it a useful faithfulness baseline.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from collections.abc import Sequence
from typing import Any, Protocol

from ragchat.prompts import NO_ANSWER, build_messages
from ragchat.text import split_sentences, tokenize
from ragchat.types import RetrievedChunk


class Generator(Protocol):
    name: str

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        history: Sequence[tuple[str, str]] = (),
    ) -> str: ...


class ExtractiveGenerator:
    """Select up to ``max_sentences`` relevant sentences and cite their sources."""

    name = "extractive"

    def __init__(
        self,
        max_sentences: int = 3,
        min_score: float = 0.2,
        relative_cutoff: float = 0.6,
        embedder: Any = None,
        semantic_weight: float = 0.5,
        answer_type_boost: float = 0.3,
    ) -> None:
        self.max_sentences = max_sentences
        self.answer_type_boost = answer_type_boost
        self.min_score = min_score
        self.relative_cutoff = relative_cutoff
        # With an embedder, sentence choice blends word overlap with meaning, which matters
        # when the question is phrased differently from the document.
        self.embedder = embedder
        self.semantic_weight = semantic_weight if embedder is not None else 0.0

    @staticmethod
    def _sentence_score(q_terms: set[str], idf: dict[str, float], sentence: str) -> float:
        s_terms = set(tokenize(sentence))
        if not s_terms or not q_terms:
            return 0.0
        # Headings ("5. Annual leave") match the query well but answer nothing.
        if len(sentence.split()) < 5 and not sentence.rstrip().endswith((".", "!", "?")):
            return 0.0
        total = sum(idf.get(t, 1.0) for t in q_terms)
        hit = sum(idf.get(t, 1.0) for t in q_terms & s_terms)
        # Favour sentences that cover the query, with a light penalty for very long ones.
        return (hit / total) / (1.0 + 0.01 * max(0, len(s_terms) - 25))

    @staticmethod
    def _with_antecedent(
        sentences: Sequence[tuple[int, float, str]],
        picked_ids: set[int],
        item: tuple[int, int, str],
    ) -> tuple[int, int, str]:
        """Prepend the previous sentence when a quote starts with a pronoun ("It has...").

        A quote like "It has the tallest volcano" means nothing alone; the sentence before it
        in the same passage says what "it" is. Both come from the document, so the answer
        stays faithful.
        """
        src, i, s = item
        if i == 0 or not _starts_with_pronoun(s) or (i - 1) in picked_ids:
            return item
        prev_src, _, prev = sentences[i - 1]
        if prev_src != src or _is_heading(prev) or len(prev.split()) > 40:
            return item
        prev = prev.rstrip()
        end = prev[-1] if prev[-1] in ".!?" else "."
        body = prev[:-1] if prev[-1] in ".!?" else prev
        return (src, i - 1, f"{body} [{src}]{end} {s}")

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        if not contexts:
            return NO_ANSWER
        q_terms = set(tokenize(question))
        wants_number = bool(_QUANTITY_QUESTION.search(question))
        sentences = [
            (src, rank_bonus, s)
            for src, rc in enumerate(contexts, start=1)
            for rank_bonus in [1.0 / (1.0 + 0.15 * (src - 1))]
            for s in split_sentences(rc.chunk.text)
        ]
        n = len(sentences) or 1
        df: dict[str, int] = {}
        for _, _, s in sentences:
            for t in set(tokenize(s)):
                df[t] = df.get(t, 0) + 1
        idf = {t: math.log(1 + n / (1 + c)) for t, c in df.items()}
        semantic = [0.0] * len(sentences)
        if self.semantic_weight > 0 and sentences:
            q_vec = self.embedder.encode([question], is_query=True)[0]
            sims = self.embedder.encode([s for _, _, s in sentences]) @ q_vec
            semantic = [max(0.0, float(x)) for x in sims]
        w = self.semantic_weight
        scored = []
        for i, (src, bonus, s) in enumerate(sentences):
            # Headings and titles ("10. Security") sit close to the question in meaning but
            # answer nothing, so they never become part of an answer.
            if _is_heading(s):
                continue
            base = ((1 - w) * self._sentence_score(q_terms, idf, s) + w * semantic[i]) * bonus
            # The expected-answer-type boost reorders candidates but never decides whether
            # to answer: that stays with the unboosted score, so abstention is unchanged.
            boost = 1.0 + self.answer_type_boost * (wants_number and _has_quantity(s))
            scored.append((base * boost, base, i, src, s))
        scored.sort(key=lambda x: (-x[0], x[2]))
        picked: list[tuple[int, int, str]] = []
        seen_text: set[str] = set()
        best = scored[0][0] if scored else 0.0
        for score, base, i, src, s in scored:
            if len(picked) >= self.max_sentences or score < self.relative_cutoff * best:
                break
            key = s.lower()
            if base < self.min_score or key in seen_text:
                continue
            seen_text.add(key)
            picked.append((src, i, s))
        if not picked:
            return NO_ANSWER
        picked = [
            self._with_antecedent(sentences, picked_set, item)
            for picked_set in [{i for _, i, _ in picked}]
            for item in picked
        ]
        # Keep the best sentence first, then the rest in reading order within each source.
        head, tail = picked[0], sorted(picked[1:], key=lambda x: (x[0], x[1]))
        parts = []
        for src, _, s in [head, *tail]:
            s = s.rstrip()
            end = s[-1] if s and s[-1] in ".!?" else "."
            body = s[:-1] if s and s[-1] in ".!?" else s
            parts.append(f"{body} [{src}]{end}")
        return " ".join(parts)


# "How long / how many / how much / how tall / when / what year" questions expect a quantity,
# so a sentence that states one is more likely to be the answer (expected answer type).
_QUANTITY_QUESTION = re.compile(
    r"\b(how (long|many|much|tall|high|big|large|far|old|often|deep|wide|heavy|fast)|"
    r"when|what (year|date|time|age|percentage|size)|how soon)\b",
    re.IGNORECASE,
)
_QUANTITY = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
    r"thirty|forty|fifty|hundred|thousand|million|billion|half|once|twice|daily|weekly|"
    r"monthly|annually|yearly)\b",
    re.IGNORECASE,
)


def _has_quantity(sentence: str) -> bool:
    return bool(_QUANTITY.search(sentence))


_PRONOUN_START = frozenset("it its they their them this these those he she his her".split())


def _is_heading(sentence: str) -> bool:
    return len(sentence.split()) < 5 and not sentence.rstrip().endswith((".", "!", "?"))


def _starts_with_pronoun(sentence: str) -> bool:
    first = sentence.split(maxsplit=1)[0].lower().strip("\"'(") if sentence.strip() else ""
    return first in _PRONOUN_START


class HFGenerator:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str | None = None,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=device or "auto"
        )

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        messages = build_messages(question, contexts, history)
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.model.device)
        kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        if self.temperature > 0:
            kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            kwargs.update(do_sample=False)
        out = self.model.generate(inputs, **kwargs)
        new_tokens = out[0][inputs.shape[-1] :]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


class OllamaGenerator:
    def __init__(
        self,
        model_name: str = "llama3.2:3b",
        host: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout: float = 120.0,
    ) -> None:
        self.name = f"ollama:{model_name}"
        self.model_name = model_name
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def is_available(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=2) as r:
                return bool(r.status == 200)
        except OSError:
            return False

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": build_messages(question, contexts, history),
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        return str(data["message"]["content"]).strip()


GENERATORS = ("extractive", "ollama", "hf", "auto")


def make_generator(kind: str, model_name: str | None = None, embedder: Any = None) -> Generator:
    """``kind`` is ``"extractive"``, ``"hf"``, ``"ollama"`` or ``"auto"``.

    ``auto`` tries Ollama on localhost, then a Hugging Face model, then falls back to extractive.
    """
    if kind == "extractive":
        return ExtractiveGenerator(embedder=embedder)
    if kind == "hf":
        return HFGenerator(model_name or "Qwen/Qwen2.5-1.5B-Instruct")
    if kind == "ollama":
        return OllamaGenerator(model_name or "llama3.2:3b")
    if kind == "auto":
        oll = OllamaGenerator(model_name or "llama3.2:3b")
        if oll.is_available():
            return oll
        try:
            return HFGenerator(model_name or "Qwen/Qwen2.5-1.5B-Instruct")
        except Exception:
            return ExtractiveGenerator(embedder=embedder)
    raise ValueError(f"Unknown generator {kind!r}")
