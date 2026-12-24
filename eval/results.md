# VaaniDocs Evaluation Results

- **Date:** 2026-12-24
- **Eval mode:** `live-llm`
- **Retrieval backend:** `bm25`
- **Questions:** 30 (27 answerable, 3 unanswerable)

## Aggregate Metrics

| Metric | Score | Value |
|---|---:|---:|
| Retrieval hit-rate (top-4) | 27/27 | 100.0% |
| Grounded-answer rate | 22/27 | 81.5% |
| Refusal correctness | 3/3 | 100.0% |
| Median retrieval latency | — | 0.06 ms |
| Median LLM latency (Sarvam-105B) | — | 2207.5 ms |

## Breakdown by Language Mix

| Language | Hit-rate | Grounded | Refusal |
|---|---:|---:|---:|
| en | 9/9 | 9/9 | 1/1 |
| hinglish | 9/9 | 6/9 | 1/1 |
| tenglish | 9/9 | 7/9 | 1/1 |

## Failures / Notes

- Q14 (`hinglish`): `Library se kitni books mil sakti hain?` — expected `sample-college-rules.md`, got `['sample-college-rules.md', 'sample-college-rules.md', 'sample-college-rules.md', 'hostel-mess.md']`
- Q17 (`hinglish`): `Overnight chutti ke liye permission kab leni padti hai?` — expected `hostel-mess.md`, got `['hostel-mess.md', 'sample-college-rules.md', 'sample-college-rules.md', 'sample-college-rules.md']`
- Q19 (`hinglish`): `Hall ticket kab milega exam se pehle?` — expected `exam-notifications.md`, got `['exam-notifications.md', 'exam-notifications.md', 'sample-college-rules.md', 'hostel-mess.md']`
- Q25 (`tenglish`): `Scholarship ki CGPA entha undali full waiver ki?` — expected `sample-college-rules.md`, got `['sample-college-rules.md', 'placement-cell.md', 'sample-college-rules.md', 'placement-cell.md']`
- Q28 (`tenglish`): `Final semester internship minimum enni weeks undali?` — expected `placement-cell.md`, got `['placement-cell.md', 'placement-cell.md', 'sample-college-rules.md', 'exam-notifications.md']`

> Offline retrieval runs evaluate `expected_source` and `expected_fact` presence in top-4 retrieved chunks and use a BM25 score threshold (`< 3.5`) as a refusal proxy. Run `python -m eval.run_eval --live` with `SARVAM_API_KEY` set in `.env` to measure live Sarvam-105B grounding, refusal accuracy, and LLM latency.
