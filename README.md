# VaaniDocs — Indic Voice RAG on Sarvam AI

Ask questions about documents **by voice in Telugu, Hindi, English, or code-mixed speech** (Hinglish/Tenglish), and get concise, cited, spoken answers grounded in your corpus — built end-to-end on Sarvam AI's stack.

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

Measured on **2026-12-24** via `python -m eval.run_eval` (offline retrieval mode, `bm25` backend):

| Metric | Score | Value |
|---|---:|---:|
| Retrieval hit-rate (top-4, answerable) | 27/27 | 100.0% |
| Grounded-answer rate (fact in top-4) | 27/27 | 100.0% |
| Refusal correctness (BM25 score `< 3.5` proxy) | 2/3 | 66.7% |
| Median retrieval latency | — | 0.02 ms |

- **Known finding (honest failure):** Q30 (*"College bus pass fee entha per semester?"*, unanswerable) scored `5.364` in BM25 because generic words (`college`, `fee`, `per`, `semester`) overlap with exam/fee chunks. In live mode, Sarvam-105B's strict grounding prompt refuses instead of trusting the BM25 score alone.
- Run `python -m eval.run_eval --live` with `SARVAM_API_KEY` set in `.env` to populate live Sarvam-105B grounding, refusal accuracy, and LLM latency in `eval/results.md`.

## Latency & Cost Accounting

Indicative per-query cost is computed in `app/sarvam_client.py` using public rates (`₹0.49/min` STT, `₹3.00/1k chars` TTS, `₹0.05/1k tokens` LLM):

| Stage | Offline Measured | Live (run with key) | Cost Basis |
|---|---:|---:|---|
| Saaras v3 STT | — | TBD (`--live` / `/ask`) | ₹0.49 / min audio |
| Retrieval (BM25 + glossary) | 0.02 ms median | — | ₹0 (local) |
| Sarvam-105B LLM | — | TBD (`eval/results.md`) | ₹0.05 / 1k tokens |
| Bulbul v3 TTS | — | TBD (cached after 1st hit) | ₹3.00 / 1k chars |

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
