# VaaniDocs — Indic Voice RAG on Sarvam AI

Ask questions about documents **by voice in Kannada, Telugu, Hindi, English, or code-mixed speech** (Kanglish/Tenglish/Hinglish), and get concise, cited, spoken answers grounded in your corpus — built end-to-end on Sarvam AI's stack.

> **Demo:** _Add a 2-minute screen-recording GIF/screenshot here after recording `DEMO_SCRIPT.md`._
> `![VaaniDocs Demo](docs/demo-placeholder.gif)`

## Architecture

```mermaid
flowchart LR
    U[User Voice / Text] -->|audio or text| UI[static/index.html]
    UI -->|/ask| STT["Saaras v3 ASR\n(mode=codemix, auto lang)"]
    STT --> EXP["Query Expand\n(Hinglish/Tenglish Glossary)"]
    UI -->|/ask-text| EXP
    EXP --> RET["Hybrid Retrieval\n(BM25 + optional all-MiniLM-L6-v2)"]
    DOCS[(docs/*.md)] --> RET
    RET -->|top-4 chunks + last 3 turns| LLM["Sarvam-105B\n(grounded, <=80 words, cited)"]
    LLM --> TTS["Bulbul v3 TTS\n(disk-cached WAV)"]
    TTS -->|transcript, answer, audio, latency, ₹/query| UI
```

## Quick Start (5 commands)

```bash
git clone https://github.com/sujithputta02/sarvam-voice-rag.git && cd sarvam-voice-rag
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add SARVAM_API_KEY from https://dashboard.sarvam.ai
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000`. Without `SARVAM_API_KEY`, VaaniDocs runs in **mock mode** so the UI, retrieval, tests, and offline eval still work end-to-end.

## Why the Sarvam Stack?

Indian students don't speak pure textbook English or pure Telugu/Hindi — they ask *"Exam fees last date eppudu, fine lekunda?"* or *"Hostel gate kitne baje band hota hai?"*.
- **Saaras v3 (`mode=codemix`)** transcribes code-mixed Indic+English audio directly with automatic language detection (`language_code=unknown`).
- **Mayura v1** (`/translate`) is wired into `app/sarvam_client.py` as an API upgrade for query normalisation beyond the deterministic glossary.
- **Sarvam-105B** handles grounded code-mixed reasoning and responds in the user's own language mix with citations (`[filename]`) or refuses when context is missing.
- **Bulbul v3** speaks natural Indian-language replies with disk caching in `.cache/tts/` to keep API spend low.

## Evaluation (`eval/questions.csv` — 30 Questions)

10 English, 10 Hinglish, and 10 Tenglish questions across all 4 corpus documents (`sample-college-rules.md`, `hostel-mess.md`, `placement-cell.md`, `exam-notifications.md`), including 3 unanswerable refusal tests.

Measured on **2026-12-24** via `python -m eval.run_eval --live` (`bm25` retrieval, **40 questions**: 10 EN, 10 Hinglish, 10 Tenglish, 10 Kanglish, including 4 unanswerable):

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
- **Kannada voice findings:** On 3 Kanglish clips, Saaras v3 `codemix` transcribed all 3 accurately in Kannada+English script (`kn-IN` `0.547` & `0.790` prob; one English-heavy query leaned `en-IN` `0.516`, now corrected by `infer_indic_lang` checking Unicode range `\u0C80-\u0CFF`). `n=13` voice benchmark hit **1045.5 ms p50 / 1473.9 ms p95** first-audio (Kanglish clips: `889 ms`, `1254 ms`, `900 ms`).

## Latency Benchmark (cache-cold, `n=10`, voice path)

Measured via `python -m eval.benchmark` on 10 fixed voice clips (4 EN, 3 Hinglish, 3 Tenglish). Full table in [eval/latency.md](eval/latency.md).

| Stage | Baseline batch `sarvam-105b` (p50 / p95) | Stream `sarvam-105b` (p50 / p95) | **Stream `sarvam-105b-conversations` (p50 / p95)** |
|---|---:|---:|---:|
| STT (`saaras:v3` codemix) | 451.0 / 499.6 ms | 368.0 / 413.8 ms | **355.0 / 401.6 ms** |
| Retrieval (BM25 + glossary) | 0.2 / 0.3 ms | 0.1 / 0.2 ms | **0.1 / 0.2 ms** |
| LLM TTFT | 1923.5 / 2858.2 ms | 4034.3 / 7284.1 ms | **148.0 / 189.6 ms** |
| LLM Total | 1923.5 / 2858.2 ms | 4052.8 / 7284.1 ms | **208.2 / 257.3 ms** |
| TTS First-byte (`bulbul:v3`) | 1552.5 / 2343.7 ms | 392.6 / 667.1 ms | **400.9 / 487.4 ms** |
| TTS Total | 1552.5 / 2343.7 ms | 1254.0 / 2324.9 ms | **1934.7 / 2815.7 ms** |
| **First-audio (E2E)** | **4148.1 / 5306.8 ms** | 4967.6 / 7633.8 ms | **929.8 / 1003.6 ms** |
| **Total completion (E2E)** | **4148.1 / 5306.8 ms** | 5948.2 / 7896.0 ms | **2403.1 / 3323.3 ms** |

- **4.5× speedup** on time-to-first-audio (**4148.1 ms → 929.8 ms p50**, **1003.6 ms p95**).
- **Streaming STT note:** A WebSocket prototype (`wss://api.sarvam.ai/speech-to-text/ws`) is behind `SARVAM_STT_STREAM=1` (requires optional `websockets` package). Batch REST remains default because it has consistent ~355 ms p50 latency for short 2–5 s queries with zero extra dependencies.

## Cost Accounting

Indicative per-query cost is computed in `app/sarvam_client.py` using public rates (`₹0.49/min` STT, `₹3.00/1k chars` TTS, `₹0.05/1k tokens` LLM). Repeated sentences hit the disk TTS cache (`0 ms`, `₹0`), and repeated transcripts hit the TTL answer cache (`ANSWER_CACHE_TTL_SECONDS=300`).

**Why BM25-only by default?** Installing `sentence-transformers` + PyTorch adds ~1.5 GB to the Docker image and pushes RAM near/over Render's 512 MB free tier. `app/retrieval.py` supports hybrid `0.5 * bm25_norm + 0.5 * cosine_norm` via `all-MiniLM-L6-v2` automatically when `numpy` and `sentence-transformers` are installed (and `DISABLE_EMBEDDINGS` is not `1`).

## Add Your Own PDFs

Drop PDFs into `docs/raw/` and run:

```bash
python scripts/ingest_pdf.py
```

This converts each PDF into heading-chunked Markdown (`<= 800` chars/chunk) in `docs/` with `<!-- source: ... -->` traceability comments.

## Tests & Deployment

```bash
pytest -v
```

Deploy to **Render** in one click using the included `Dockerfile` and `render.yaml` (reads `PORT` from env, health check on `/health`, set `SARVAM_API_KEY` in the Render dashboard).

## Project Layout

- `app/main.py` — FastAPI routes (`/`, `/health`, `/ask-text`, `/ask`, `/reset-session`), 3-turn memory
- `app/sarvam_client.py` — REST client (Saaras v3, Sarvam-105B, Bulbul v3, Mayura v1), TTS cache, sanitized HTTP 403/retry handling
- `app/retrieval.py` — Heading-aware BM25 + optional hybrid embedding retrieval
- `app/query_expand.py` — Hinglish & Tenglish glossary expansion
- `scripts/ingest_pdf.py` — PDF → chunked Markdown pipeline
- `static/index.html` — Zero-build dark-mode voice UI
- `eval/` — 30-question eval set, runner, and `results.md`
- `tests/` — Pytest suite (16 tests, mocked Sarvam HTTP/client)

## Roadmap

- [ ] Run `eval/run_eval --live` and record live Saaras v3 + Sarvam-105B + Bulbul v3 latencies
- [ ] Ingest real DSU academic calendar, exam rules, and hostel PDFs into `docs/`
- [ ] Add streaming STT/TTS with barge-in
- [ ] Add Mayura v1 translation fallback toggle in UI for rare code-mixed queries
