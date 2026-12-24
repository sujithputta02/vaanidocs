# VaaniDocs Evaluation Results

- **Date:** 2026-12-24
- **Eval mode:** `offline-retrieval`
- **Retrieval backend:** `bm25`
- **Questions:** 30 (27 answerable, 3 unanswerable)

## Aggregate Metrics

| Metric | Score | Value |
|---|---:|---:|
| Retrieval hit-rate (top-4) | 27/27 | 100.0% |
| Grounded-answer rate | 27/27 | 100.0% |
| Refusal correctness | 2/3 | 66.7% |
| Median retrieval latency | — | 0.02 ms |
| Median LLM latency (Sarvam-105B) | — | not measured (offline run) |

## Breakdown by Language Mix

| Language | Hit-rate | Grounded | Refusal |
|---|---:|---:|---:|
| en | 9/9 | 9/9 | 1/1 |
| hinglish | 9/9 | 9/9 | 1/1 |
| tenglish | 9/9 | 9/9 | 0/1 |

## Failures / Notes

- Q30 (`tenglish`, unanswerable): `College bus pass fee entha per semester?` — refusal_ok=False top_score=5.364

> Offline retrieval runs evaluate `expected_source` and `expected_fact` presence in top-4 retrieved chunks and use a BM25 score threshold (`< 3.5`) as a refusal proxy. Run `python -m eval.run_eval --live` with `SARVAM_API_KEY` set in `.env` to measure live Sarvam-105B grounding, refusal accuracy, and LLM latency.
