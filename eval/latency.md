# VaaniDocs Latency Benchmark (cache-cold, voice path)

- **Updated:** 2026-12-24
- **Fixture:** 10 fixed questions (4 EN, 3 Hinglish, 3 Tenglish), same WAV clips across runs
- **Metric definitions:** `first_audio_ms` = user stops speaking → first playable audio byte ready; `total_ms` = full answer audio complete.

## baseline (`model=sarvam-105b`, `mode=batch`, `n=10`, cache-hit rate=0%)

| Stage | p50 (ms) | p95 (ms) |
|---|---:|---:|
| STT (`saaras:v3` codemix) | 451.0 | 499.6 |
| Retrieval (BM25 + glossary) | 0.2 | 0.3 |
| LLM TTFT | 1923.5 | 2858.2 |
| LLM Total | 1923.5 | 2858.2 |
| TTS First-byte (`bulbul:v3`) | 1552.5 | 2343.7 |
| TTS Total | 1552.5 | 2343.7 |
| **First-audio (E2E)** | **4148.1** | **5306.8** |
| **Total completion (E2E)** | **4148.1** | **5306.8** |

## stream-105b (`model=sarvam-105b`, `mode=stream`, `n=10`, cache-hit rate=0%)

| Stage | p50 (ms) | p95 (ms) |
|---|---:|---:|
| STT (`saaras:v3` codemix) | 368.0 | 413.8 |
| Retrieval (BM25 + glossary) | 0.1 | 0.2 |
| LLM TTFT | 4034.3 | 7284.1 |
| LLM Total | 4052.8 | 7284.1 |
| TTS First-byte (`bulbul:v3`) | 392.6 | 667.1 |
| TTS Total | 1254.0 | 2324.9 |
| **First-audio (E2E)** | **4967.6** | **7633.8** |
| **Total completion (E2E)** | **5948.2** | **7896.0** |

## stream-conversations (`model=sarvam-105b-conversations`, `mode=stream`, `n=10`, cache-hit rate=0%)

| Stage | p50 (ms) | p95 (ms) |
|---|---:|---:|
| STT (`saaras:v3` codemix) | 355.0 | 401.6 |
| Retrieval (BM25 + glossary) | 0.1 | 0.2 |
| LLM TTFT | 148.0 | 189.6 |
| LLM Total | 208.2 | 257.3 |
| TTS First-byte (`bulbul:v3`) | 400.9 | 487.4 |
| TTS Total | 1934.7 | 2815.7 |
| **First-audio (E2E)** | **929.8** | **1003.6** |
| **Total completion (E2E)** | **2403.1** | **3323.3** |

## stream-conversations-n13 (`model=sarvam-105b-conversations`, `mode=stream`, `n=13`, cache-hit rate=0%)

| Stage | p50 (ms) | p95 (ms) |
|---|---:|---:|
| STT (`saaras:v3` codemix) | 368.0 | 831.6 |
| Retrieval (BM25 + glossary) | 0.1 | 0.2 |
| LLM TTFT | 182.0 | 318.0 |
| LLM Total | 260.0 | 357.9 |
| TTS First-byte (`bulbul:v3`) | 402.4 | 595.6 |
| TTS Total | 2547.4 | 3201.2 |
| **First-audio (E2E)** | **1045.5** | **1473.9** |
| **Total completion (E2E)** | **3146.3** | **4023.1** |
