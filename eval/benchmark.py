"""Voice-pipeline latency benchmark for VaaniDocs.

Runs 10 fixed questions (mix EN / Hinglish / Tenglish) through the real voice
path (STT -> retrieval -> LLM -> TTS) with cold cache, reporting p50 and p95
per stage and writing results to eval/latency.md.

Test audio clips are generated ONCE via Bulbul v3 TTS and stored in
`.cache/bench_audio/` so before/after runs compare the exact same 10 inputs
without spending extra TTS credits.

Usage:
    python -m eval.benchmark --label baseline --mode batch
    python -m eval.benchmark --label optimized --mode stream
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import sarvam_client as sarvam  # noqa: E402
from app.main import SYSTEM, answer as batch_answer  # noqa: E402
from app.query_expand import expand  # noqa: E402
from app.retrieval import Index  # noqa: E402

AUDIO_CACHE = ROOT / ".cache" / "bench_audio"
LATENCY_MD = Path(__file__).parent / "latency.md"
RESULTS_JSON = Path(__file__).parent / ".bench_runs.json"

BENCH_QUESTIONS = [
    ("en", "en-IN", "What is the last date to pay exam fees without fine?"),
    ("en", "en-IN", "How much attendance do I need to write exams?"),
    ("en", "en-IN", "When does the hostel gate close?"),
    ("en", "en-IN", "How much does revaluation cost per subject?"),
    ("hinglish", "hi-IN", "Exam fees bharne ki last date kya hai bina fine ke?"),
    ("hinglish", "hi-IN", "Hostel gate kitne baje band hota hai?"),
    ("hinglish", "hi-IN", "Placement registration ki last date kya hai?"),
    ("tenglish", "te-IN", "Exam fees last date eppudu fine lekunda?"),
    ("tenglish", "te-IN", "Scholarship ki CGPA entha undali full waiver ki?"),
    ("tenglish", "te-IN", "Revaluation fee entha per subject?"),
    ("kanglish", "kn-IN", "Exam fees katbeku last date yavaga, fine illa de?"),
    ("kanglish", "kn-IN", "Attendance eshtu percent beku exam bareyoke?"),
    ("kanglish", "kn-IN", "Hostel gate eshtu gantege close aagutte?"),
]


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 1)


def _ensure_audio_clips() -> list[tuple[str, str, str, bytes]]:
    AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
    clips: list[tuple[str, str, str, bytes]] = []
    for i, (tag, lang, text) in enumerate(BENCH_QUESTIONS, start=1):
        wav_path = AUDIO_CACHE / f"q{i:02d}_{tag}.wav"
        if not wav_path.exists():
            print(f"[bench] generating fixture audio {wav_path.name}...")
            resp = sarvam.synthesize(text, language_code=lang, use_cache=True)
            b64 = resp.get("audio_b64", "")
            if not b64:
                raise RuntimeError(f"TTS returned empty audio for {text}")
            wav_path.write_bytes(base64.b64decode(b64))
        clips.append((tag, lang, text, wav_path.read_bytes()))
    return clips


def _run_batch(clips: list[tuple[str, str, str, bytes]], idx: Index) -> list[dict]:
    """Baseline sequential batch pipeline: STT -> retrieval -> LLM -> TTS."""
    rows: list[dict] = []
    for i, (tag, lang, orig_q, audio) in enumerate(clips, start=1):
        t_start = time.perf_counter()
        stt = sarvam.transcribe(audio, f"q{i}.wav", language_code="unknown", mode="codemix", content_type="audio/wav")
        stt_ms = float(stt["latency_ms"])
        transcript = (stt.get("transcript") or orig_q).strip()
        detected = stt.get("language_code") or lang

        t_r = time.perf_counter()
        hits = idx.search(expand(transcript), k=4)
        ret_ms = (time.perf_counter() - t_r) * 1000.0
        ctx = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits) or "(no hits)"

        llm = sarvam.chat(SYSTEM, f"CONTEXT:\n{ctx}\n\nQUESTION: {transcript}")
        llm_ms = float(llm["latency_ms"])

        tts = sarvam.synthesize(llm["text"], language_code=detected, use_cache=False)
        tts_ms = float(tts["latency_ms"])

        total_ms = (time.perf_counter() - t_start) * 1000.0
        rows.append({
            "i": i,
            "lang": tag,
            "detected": detected,
            "stt_ms": stt_ms,
            "retrieval_ms": round(ret_ms, 2),
            "llm_ttft_ms": llm_ms,      # batch has no streaming TTFT
            "llm_total_ms": llm_ms,
            "tts_first_byte_ms": tts_ms,  # batch has no streaming first byte
            "tts_total_ms": tts_ms,
            "first_audio_ms": round(total_ms, 1),
            "total_ms": round(total_ms, 1),
            "answer_len": len(llm["text"]),
            "cache_hit": False,
        })
        print(
            f"  [batch {i:>2}/10 {tag:<8}] stt={stt_ms:>4.0f}ms "
            f"llm={llm_ms:>5.0f}ms tts={tts_ms:>5.0f}ms first={total_ms:>5.0f}ms"
        )
    return rows


async def _run_stream(clips: list[tuple[str, str, str, bytes]], model: str) -> list[dict]:
    """Optimized async pipeline: keep-alive + stream LLM -> sentence-chunked stream TTS."""
    from app.main import run_voice_stream_metrics

    await sarvam.warm_connections()
    rows: list[dict] = []
    for i, (tag, lang, orig_q, audio) in enumerate(clips, start=1):
        m = await run_voice_stream_metrics(
            audio,
            filename=f"q{i}.wav",
            content_type="audio/wav",
            model_override=model,
            use_tts_cache=False,
            use_answer_cache=False,
        )
        m["i"] = i
        m["lang"] = tag
        rows.append(m)
        print(
            f"  [stream {i:>2}/10 {tag:<8}] stt={m['stt_ms']:>4.0f}ms "
            f"ttft={m['llm_ttft_ms']:>4.0f}ms llm={m['llm_total_ms']:>5.0f}ms "
            f"tts_fb={m['tts_first_byte_ms']:>4.0f}ms first={m['first_audio_ms']:>5.0f}ms "
            f"total={m['total_ms']:>5.0f}ms"
        )
    return rows


def _summarize(rows: list[dict]) -> dict:
    keys = [
        "stt_ms",
        "retrieval_ms",
        "llm_ttft_ms",
        "llm_total_ms",
        "tts_first_byte_ms",
        "tts_total_ms",
        "first_audio_ms",
        "total_ms",
    ]
    out: dict = {"n": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows]
        out[k] = {"p50": _pct(vals, 50), "p95": _pct(vals, 95)}
    out["cache_hit_rate"] = round(sum(1 for r in rows if r.get("cache_hit")) / max(len(rows), 1), 3)
    return out


def _write_latency_md(all_runs: dict) -> None:
    lines = [
        "# VaaniDocs Latency Benchmark (cache-cold, voice path)",
        "",
        f"- **Updated:** {dt.date.today().isoformat()}",
        "- **Fixture:** 10 fixed questions (4 EN, 3 Hinglish, 3 Tenglish), same WAV clips across runs",
        "- **Metric definitions:** `first_audio_ms` = user stops speaking → first playable audio byte ready; `total_ms` = full answer audio complete.",
        "",
    ]
    for label, entry in all_runs.items():
        s = entry["summary"]
        lines.extend([
            f"## {label} (`model={entry.get('model', 'sarvam-105b')}`, `mode={entry['mode']}`, `n={s['n']}`, cache-hit rate={s['cache_hit_rate']:.0%})",
            "",
            "| Stage | p50 (ms) | p95 (ms) |",
            "|---|---:|---:|",
            f"| STT (`saaras:v3` codemix) | {s['stt_ms']['p50']} | {s['stt_ms']['p95']} |",
            f"| Retrieval (BM25 + glossary) | {s['retrieval_ms']['p50']} | {s['retrieval_ms']['p95']} |",
            f"| LLM TTFT | {s['llm_ttft_ms']['p50']} | {s['llm_ttft_ms']['p95']} |",
            f"| LLM Total | {s['llm_total_ms']['p50']} | {s['llm_total_ms']['p95']} |",
            f"| TTS First-byte (`bulbul:v3`) | {s['tts_first_byte_ms']['p50']} | {s['tts_first_byte_ms']['p95']} |",
            f"| TTS Total | {s['tts_total_ms']['p50']} | {s['tts_total_ms']['p95']} |",
            f"| **First-audio (E2E)** | **{s['first_audio_ms']['p50']}** | **{s['first_audio_ms']['p95']}** |",
            f"| **Total completion (E2E)** | **{s['total_ms']['p50']}** | **{s['total_ms']['p95']}** |",
            "",
        ])
    LATENCY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--mode", choices=["batch", "stream"], default="batch")
    parser.add_argument("--model", default=os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b"))
    args = parser.parse_args()

    if sarvam.is_mock():
        print("[bench] ERROR: SARVAM_API_KEY not set in .env (mock mode active).", file=sys.stderr)
        return 1

    clips = _ensure_audio_clips()
    if args.mode == "batch":
        idx = Index(enable_embeddings=False)
        rows = _run_batch(clips, idx)
    else:
        import asyncio
        rows = asyncio.run(_run_stream(clips, args.model))

    summary = _summarize(rows)
    print(f"\n=== {args.label} (n={summary['n']}, model={args.model}, mode={args.mode}) ===")
    for k in ("stt_ms", "retrieval_ms", "llm_ttft_ms", "llm_total_ms", "tts_first_byte_ms", "tts_total_ms", "first_audio_ms", "total_ms"):
        print(f"  {k:<18}: p50={summary[k]['p50']:>7.1f} ms   p95={summary[k]['p95']:>7.1f} ms")

    all_runs = {}
    if RESULTS_JSON.exists():
        try:
            all_runs = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            all_runs = {}
    all_runs[args.label] = {
        "date": dt.date.today().isoformat(),
        "mode": args.mode,
        "model": args.model,
        "summary": summary,
        "rows": rows,
    }
    RESULTS_JSON.write_text(json.dumps(all_runs, indent=2), encoding="utf-8")
    _write_latency_md(all_runs)
    print(f"\nWrote {LATENCY_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
