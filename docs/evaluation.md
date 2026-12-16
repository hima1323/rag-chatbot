# How Folio is evaluated

Run everything with one command:

```bash
ragchat eval                          # offline suite, under a minute on a laptop CPU
ragchat eval --suite neural --nli     # neural models and an NLI faithfulness judge (GPU)
```

Results are written to `eval/results/<suite>.md` and `.json`.

## Question sets

| File | Questions | What it tests |
|---|---:|---|
| `eval/qa.jsonl` | 44 answerable + 15 unanswerable | Questions that reuse the documents' wording, plus off-topic and near-miss questions with no answer in the documents |
| `eval/qa_paraphrase.jsonl` | 28 answerable | The same facts asked in different words, e.g. "Which planet would float in a big enough bath?" for Saturn's density |

Each answerable item names the gold document and page and one or more key phrases the answer
must contain (`"a|b"` means either phrase counts).

## Metrics

| Metric | Definition |
|---|---|
| hit@1, hit@4 | Share of answerable questions where a passage from the gold page is ranked first, or in the top 4 |
| MRR | Mean reciprocal rank of the first gold passage |
| answer_acc | The answer contains every key phrase (case-insensitive) |
| citation_acc | The answer cites at least one passage from the gold page |
| faithfulness | Share of answer sentences supported by the passage they cite. Offline: at least 80% of the sentence's content words appear in the cited passage. With `--nli`: `cross-encoder/nli-deberta-v3-small` must judge the passage to entail the sentence. Uncited sentences count as unsupported |
| abstain_acc | Share of unanswerable questions that are declined |
| false_abstain | Share of answerable questions that are wrongly declined |

Retrieval is scored on the raw top 4, before the relevance check, so retrieval and declining
are measured separately.

## Choosing the decline threshold

The pipeline declines when the best cosine similarity between the question and any retrieved
sentence is below a threshold (WordLlama: 0.25; LSA fallback: share of question words found,
0.34). Sweeping the threshold over all 87 questions:

| Threshold | Unanswerable declined | Answerable wrongly declined |
|---:|---:|---:|
| 0.15 | 0.00 | 0.00 |
| 0.20 | 0.27 | 0.00 |
| **0.25 (default)** | **0.40** | **0.00** |
| 0.30 | 0.47 | 0.08 |
| 0.35 | 0.60 | 0.15 |
| 0.40 | 0.67 | 0.19 |

0.25 is the highest value that never refuses an answerable question. Wrongly refusing a
question the documents do answer is the worse failure for a document assistant, because the
user then stops trusting it. (In the end-to-end run the extractive answerer declines one more
unanswerable question by itself, giving 0.47.)

Questions that slip through share the documents' vocabulary: "How many moons does Uranus
have?" retrieves the Uranus paragraph, which is about its tilt. A static embedding cannot tell
that the specific fact is missing. I also tried requiring every question word to have a close
match in one passage; single-word embeddings were too noisy and it separated the two groups
worse than sentence similarity. In neural mode the LLM reads the passages and is instructed to
reply "I couldn't find that in the documents." when they do not answer, which handles these
cases.

## Chunking

Fixed, sentence and recursive chunking were compared at 60, 120 and 200 words with a quarter
overlap. All reach hit@4 = 1.00 on same-wording questions. On paraphrases, 200-word chunks
were worst for every strategy (hit@1 0.75) because a long chunk's embedding averages several
topics. Recursive splitting at 120 words scored best (hit@1 0.89, MRR 0.93); the default keeps
sentence packing at 120 words (0.86, 0.91), which is close and gives tidier citations.
