# VaaniDocs — Indic Voice RAG on Sarvam AI

**Live Demo:** https://vaanidocs-0snm.onrender.com  
*(Free tier may cold-start ~30–60 s after idle; `.github/workflows/keep-warm.yml` pings `/health` every 10 minutes.)*

Ask questions about documents **by voice in Kannada, Telugu, Hindi, English, or code-mixed speech** (Kanglish/Tenglish/Hinglish), and get concise, cited, spoken answers grounded in your corpus — built end-to-end on Sarvam AI's stack.

## Architecture

```mermaid
flowchart LR
    U[User Voice / Text] -->|audio or text| UI[static/index.html]
    UI -->|/ask-stream| STT["Saaras v3 ASR\n(mode=codemix, auto lang)"]
    STT --> EXP["Query Expand\n(Kannada/Telugu/Hindi Glossary)"]
    UI -->|/ask-text-stream| EXP
    EXP --> RET["BM25 Retrieval\n(optional all-MiniLM-L6-v2)"]
    DOCS[(docs/*.md)] --> RET
    RET -->|top-3 chunks + last 3 turns| LLM["Sarvam-105B-conversations\n(SSE stream, <=60 words)"]
    LLM -->|SentenceBuffer| TTS["Bulbul v3 TTS\n(/text-to-speech/stream MP3)"]
    TTS -->|transcript, answer, audio, latency, ₹/query| UI
```

## Quick Start (5 commands)

```bash
git clone https://github.com/sujithputta02/vaanidocs.git && cd vaanidocs
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # add SARVAM_API_KEY from https://dashboard.sarvam.ai
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000`. Without `SARVAM_API_KEY`, VaaniDocs runs in **mock mode** so the UI, retrieval, tests, and offline eval still work end-to-end.

## Why the Sarvam Stack?

Indian students don't speak pure textbook English or pure Indic — they ask *"Exam fees katbeku last date yavaga, fine illa de?"* (Kanglish), *"Exam fees last date eppudu, fine lekunda?"* (Tenglish), or *"Hostel gate kitne baje band hota hai?"* (Hinglish).
- **Saaras v3 (`mode=codemix`)** transcribes code-mixed Indic+English audio directly with automatic language detection (`language_code=unknown`).
- **Mayura v1** (`/translate`) is wired into `app/sarvam_client.py` as an API upgrade for query normalisation beyond the deterministic Kannada/Telugu/Hindi glossary.
- **Sarvam-105B-conversations** handles grounded code-mixed reasoning with **148 ms TTFT p50** and replies in the user's own language mix (or refuses cleanly when context is missing).
- **Bulbul v3** (`/text-to-speech/stream`) streams raw MP3 chunks starting at **~400 ms first-byte** with disk caching in `.cache/tts/` to keep API spend low.

## Evaluation (`eval/questions.csv` — 40 Questions)

10 English, 10 Hinglish, 10 Tenglish, and 10 Kanglish questions across all 4 corpus documents (`sample-college-rules.md`, `hostel-mess.md`, `placement-cell.md`, `exam-notifications.md`), including 4 unanswerable refusal tests.

Measured on **2026-12-24** via `python -m eval.run_eval --live` (`bm25` retrieval, 40 questions):

| Model | Retrieval hit-rate | Grounded | Refusals | Median LLM (non-stream) |
|---|---:|---:|---:|---:|
| `sarvam-105b` (30 Q, before Kanglish) | 27/27 (100%) | 22/27 (81.5%) | 3/3 (100%) | 2207.5 ms |
| **`sarvam-105b-conversations` (40 Q, default)** | **36/36 (100%)** | **34/36 (94.4%)** | **4/4 (100%)** | **364.5 ms** |

| Language | Hit-rate | Grounded | Refusal |
|---|---:|---:|---:|
| English (`en`) | 9/9 | 9/9 | 1/1 |
| Hinglish (`hinglish`) | 9/9 | 8/9 | 1/1 |
| Tenglish (`tenglish`) | 9/9 | 8/9 | 1/1 |
| **Kanglish (`kanglish`)** | **9/9** | **9/9** | **1/1** |

- Switch models anytime with `SARVAM_CHAT_MODEL=sarvam-105b` (or `sarvam-105b-conversations`).
- **Kannada voice findings:** On 3 Kanglish clips, Saaras v3 `codemix` transcribed all 3 accurately in Kannada+English script (`kn-IN` `0.547` & `0.790` prob; one English-heavy query leaned `en-IN` `0.516`, corrected by `infer_indic_lang` checking Unicode `\u0C80-\u0CFF`). Typed questions also infer `kn-IN` / `te-IN` / `hi-IN` from glossary cues + Unicode script when no language is specified.

## Latency Benchmark (`eval/latency.md`)

**Methodology:** Sample college corpus (4 Markdown docs), reusable fixture WAV clips generated once via Bulbul v3 TTS, **cache-cold** (`use_tts_cache=False`, `use_answer_cache=False`), keep-alive TLS connections pre-warmed before the loop, `n=10` (4 EN, 3 Hinglish, 3 Tenglish) for baseline vs optimized A/B, and `n=13` after adding 3 Kanglish clips.

| Stage | Baseline batch `sarvam-105b` (n=10, p50 / p95) | Stream `sarvam-105b` (n=10, p50 / p95) | **Stream `sarvam-105b-conversations` (n=13, p50 / p95)** |
|---|---:|---:|---:|
| STT (`saaras:v3` codemix) | 451.0 / 499.6 ms | 368.0 / 413.8 ms | **368.0 / 831.6 ms** |
| Retrieval (BM25 + glossary) | 0.2 / 0.3 ms | 0.1 / 0.2 ms | **0.1 / 0.2 ms** |
| LLM TTFT | 1923.5 / 2858.2 ms | 4034.3 / 7284.1 ms | **182.0 / 318.0 ms** |
| LLM Total | 1923.5 / 2858.2 ms | 4052.8 / 7284.1 ms | **260.0 / 357.9 ms** |
| TTS First-byte (`bulbul:v3`) | 1552.5 / 2343.7 ms | 392.6 / 667.1 ms | **402.4 / 595.6 ms** |
| TTS Total | 1552.5 / 2343.7 ms | 1254.0 / 2324.9 ms | **2547.4 / 3201.2 ms** |
| **First-audio (E2E)** | **4148.1 / 5306.8 ms** | 4967.6 / 7633.8 ms | **1045.5 / 1473.9 ms** |
| **Total completion (E2E)** | **4148.1 / 5306.8 ms** | 5948.2 / 7896.0 ms | **3146.3 / 4023.1 ms** |

- **n=10 A/B speedup (before Kanglish):** `sarvam-105b-conversations` streaming hit **929.8 ms p50 / 1003.6 ms p95** first-audio (**4.5× faster** than baseline `4148.1 ms`).
- **Kanglish-only clips (`n=3`):** `889 ms`, `1254 ms`, `900 ms` first-audio (**p50 = 900 ms**).
- **Streaming STT note:** A WebSocket prototype (`wss://api.sarvam.ai/speech-to-text/ws`) sits behind `SARVAM_STT_STREAM=1` (requires optional `websockets` package). Batch REST stays default (~368 ms p50, zero extra deps).

## Abuse Protection & Cost Accounting

- In-memory sliding-window rate limiter: **10 requests/minute per IP** on `/ask`, `/ask-stream`, `/ask-text`, and `/ask-text-stream` (HTTP `429` with clear message).
- Upload & input caps: max **5 MB** audio (`413`), max **500 chars** question (`422`).
- Indicative per-query cost in `app/sarvam_client.py`: `₹0.49/min` STT, `₹3.00/1k chars` TTS, `₹0.05/1k tokens` LLM. Repeated sentences hit the disk TTS cache (`0 ms`, `₹0`), and repeated transcripts hit the TTL answer cache (`ANSWER_CACHE_TTL_SECONDS=300`).

## Add Your Own PDFs

Drop PDFs into `docs/raw/` and run:

```bash
python scripts/ingest_pdf.py
```

Converts each PDF into heading-chunked Markdown (`<= 800` chars/chunk) in `docs/` with `<!-- source: ... -->` traceability comments.

## Tests & Deployment

```bash
pytest -v
```

30 unit tests (mocked Sarvam HTTP/client — zero live API calls during tests).

Deployed on **Render** (free tier Python Blueprint via `render.yaml`, health check on `/health`, `SARVAM_API_KEY` set in Render's Environment tab).

## Project Layout

- `app/main.py` — FastAPI routes (`/`, `/health`, `/ask-stream`, `/ask-text-stream`, `/ask`, `/ask-text`, `/reset-session`), 3-turn memory, rate limiter
- `app/sarvam_client.py` — Async keep-alive + streaming client (Saaras v3, Sarvam-105B-conversations, Bulbul v3, Mayura v1), `SentenceBuffer`, TTS cache, citation stripping
- `app/retrieval.py` — Heading-aware BM25 + optional hybrid embedding retrieval (`0.5/0.5`)
- `app/query_expand.py` — Kannada/Telugu/Hindi code-mixed glossary + typed-question language inference
- `scripts/ingest_pdf.py` — PDF → chunked Markdown pipeline
- `static/index.html` — Zero-build dark-mode voice UI (Web Audio gapless queue, 16 kHz WAV encoder, barge-in)
- `eval/` — 40-question eval set, `benchmark.py`, `results.md`, and `latency.md`
- `tests/` — Pytest suite (30 tests, mocked Sarvam client)

## Roadmap

- [ ] Ingest real DSU academic calendar, exam rules, and hostel PDFs into `docs/`
- [ ] Add Mayura v1 translation fallback toggle in UI for rare code-mixed queries
- [ ] Enable optional `sentence-transformers` hybrid retrieval on a >512 MB host
