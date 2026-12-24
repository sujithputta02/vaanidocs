"""VaaniDocs FastAPI app — low-latency Indic Voice RAG on Sarvam AI."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import sarvam_client as sarvam
from .query_expand import expand, infer_lang_from_text
from .retrieval import Index

STATIC = Path(__file__).resolve().parent.parent / "static"
index = Index()

# Shorter system prompt to minimize LLM prompt tokens and TTFT.
SYSTEM = (
    "You are VaaniDocs, a concise voice assistant. "
    "Answer ONLY from CONTEXT; if missing, say so in the user's language and end with [none]. "
    "Match the user's language mix (English, Kannada/Kanglish, Telugu/Tenglish, or Hindi/Hinglish). "
    "Max 60 words (spoken aloud). End with [filename.md]."
)

MAX_TURNS = 3
MAX_CONTEXT_CHARS = 1200
TOP_K = 3
ANSWER_CACHE_TTL = int(os.getenv("ANSWER_CACHE_TTL_SECONDS", "300"))
MAX_AUDIO_BYTES = 5 * 1024 * 1024  # 5 MB upload limit
MAX_QUESTION_CHARS = 500
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_PER_MIN", "10"))
RATE_LIMIT_WINDOW_SECS = 60.0

_MEMORY: dict[str, deque[dict[str, str]]] = defaultdict(lambda: deque(maxlen=MAX_TURNS * 2))
_ANSWER_CACHE: dict[str, tuple[float, dict]] = {}
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_NORM_RE = re.compile(r"\s+")


def _client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(request: Request) -> None:
    if RATE_LIMIT_REQUESTS <= 0:
        return
    ip = _client_ip(request)
    now = time.monotonic()
    bucket = _RATE_BUCKETS[ip]
    cutoff = now - RATE_LIMIT_WINDOW_SECS
    while bucket and bucket[0] <= cutoff:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({RATE_LIMIT_REQUESTS} requests per minute). Please wait a moment and try again.",
        )
    bucket.append(now)


def _resolve_text_lang(question: str, requested_lang: str | None) -> str:
    req = (requested_lang or "").strip()
    if not req or req in ("en-IN", "unknown", "auto"):
        return infer_lang_from_text(question, default="en-IN")
    return req


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Pre-warm TLS keep-alive pool to api.sarvam.ai at startup.
    await sarvam.warm_connections()
    yield


app = FastAPI(title="VaaniDocs — Indic Voice RAG on Sarvam", lifespan=lifespan)


def _norm_question(text: str) -> str:
    return _NORM_RE.sub(" ", (text or "").lower().strip(" ?!.,"))


def _cache_key(transcript: str, model: str) -> str:
    raw = f"{model}|{_norm_question(transcript)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _cache_get(transcript: str, model: str) -> dict | None:
    if ANSWER_CACHE_TTL <= 0:
        return None
    key = _cache_key(transcript, model)
    entry = _ANSWER_CACHE.get(key)
    if not entry:
        return None
    ts, val = entry
    if time.time() - ts > ANSWER_CACHE_TTL:
        _ANSWER_CACHE.pop(key, None)
        return None
    return val


def _cache_set(transcript: str, model: str, val: dict) -> None:
    if ANSWER_CACHE_TTL <= 0:
        return
    key = _cache_key(transcript, model)
    _ANSWER_CACHE[key] = (time.time(), val)


def _build_context(question: str, k: int = TOP_K, max_chars: int = MAX_CONTEXT_CHARS) -> tuple[list[dict], str, float, str]:
    t0 = time.perf_counter()
    expanded_q = expand(question)
    hits = index.search(expanded_q, k=k)
    parts: list[str] = []
    used = 0
    for h in hits:
        piece = f"[{h['source']}] {h['text']}"
        if used + len(piece) > max_chars and parts:
            break
        parts.append(piece)
        used += len(piece) + 2
    ctx = "\n\n".join(parts) if parts else "(no relevant chunks)"
    ret_ms = (time.perf_counter() - t0) * 1000.0
    return hits, ctx, ret_ms, expanded_q


def _get_history(session_id: str) -> list[dict[str, str]]:
    if not session_id:
        return []
    return list(_MEMORY[session_id])


def _record_turn(session_id: str, question: str, answer_text: str) -> None:
    if not session_id:
        return
    buf = _MEMORY[session_id]
    buf.append({"role": "user", "content": question})
    buf.append({"role": "assistant", "content": answer_text})


def _clear_session(session_id: str) -> None:
    _MEMORY.pop(session_id, None)


def _ndjson(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


# ---------------- Core streaming pipeline (shared by /ask-stream & benchmark) ----------------

async def _stream_answer_events(
    question: str,
    lang: str,
    *,
    session_id: str = "default",
    stt_ms: float | None = None,
    transcript: str | None = None,
    audio_secs: float = 0.0,
    model_override: str | None = None,
    use_tts_cache: bool = True,
    use_answer_cache: bool = True,
) -> AsyncIterator[dict]:
    """Yield timed NDJSON events as LLM tokens and TTS audio chunks arrive."""
    t_pipeline = time.perf_counter()
    model = sarvam.get_chat_model(model_override)
    tts_lang = lang if lang and lang != "unknown" else "en-IN"

    hits, context, ret_ms, expanded_q = _build_context(question)
    cached = _cache_get(question, model) if use_answer_cache else None

    yield {
        "type": "meta",
        "question": question,
        "transcript": transcript,
        "detected_language": tts_lang,
        "expanded_query": expanded_q,
        "citations": hits,
        "retrieval_mode": index.mode,
        "model": model,
        "mock": sarvam.is_mock(),
        "cache_hit": cached is not None,
        "stt_ms": round(stt_ms, 1) if stt_ms is not None else None,
        "retrieval_ms": round(ret_ms, 2),
    }

    if cached is not None:
        ans_text = sarvam.strip_citations_for_display(cached["answer"])
        _record_turn(session_id, question, ans_text)
        first_audio_ms: float | None = None
        if cached.get("audio_b64"):
            first_audio_ms = (time.perf_counter() - t_pipeline) * 1000.0 + (stt_ms or 0.0)
            yield {
                "type": "audio",
                "index": 0,
                "mime": "audio/mpeg",
                "b64": cached["audio_b64"],
                "first": True,
            }
        total_ms = (time.perf_counter() - t_pipeline) * 1000.0 + (stt_ms or 0.0)
        yield {
            "type": "done",
            "answer": ans_text,
            "cache_hit": True,
            "model": model,
            "session_turns": len(_MEMORY[session_id]) // 2 if session_id else 0,
            "latency_ms": {
                **({"stt": round(stt_ms, 1)} if stt_ms is not None else {}),
                "retrieval": round(ret_ms, 2),
                "llm_ttft": 0.0,
                "llm_total": 0.0,
                "tts_first_byte": 0.0,
                "tts_total": 0.0,
                "first_audio": round(first_audio_ms if first_audio_ms is not None else total_ms, 1),
                "total": round(total_ms, 1),
            },
            "est_cost_inr": sarvam.est_cost_inr(audio_seconds=audio_secs, tts_chars=0),
        }
        return

    # Stream LLM -> buffer sentences -> kick off TTS concurrently on sentence 1!
    history = _get_history(session_id)
    sent_buf = sarvam.SentenceBuffer(min_chars=12)
    tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
    audio_out_queue: asyncio.Queue[dict | None] = asyncio.Queue()

    llm_t0 = time.perf_counter()
    llm_ttft_ms: float | None = None
    llm_total_ms = 0.0
    full_tokens: list[str] = []

    tts_t0_holder: list[float] = []
    tts_first_byte_ms: float | None = None
    tts_total_ms = 0.0
    first_audio_ms: float | None = None
    all_audio_bytes = bytearray()

    async def tts_worker() -> None:
        nonlocal tts_first_byte_ms, tts_total_ms, first_audio_ms
        idx_chunk = 0
        while True:
            sentence = await tts_queue.get()
            if sentence is None:
                break
            speakable = sarvam.strip_citations_for_tts(sentence)
            if not speakable:
                continue
            if not tts_t0_holder:
                tts_t0_holder.append(time.perf_counter())
            try:
                async for raw in sarvam.async_synthesize_stream(
                    speakable,
                    language_code=tts_lang,
                    use_cache=use_tts_cache,
                    codec="mp3",
                    sample_rate=24000,
                ):
                    now = time.perf_counter()
                    if tts_first_byte_ms is None:
                        tts_first_byte_ms = (now - tts_t0_holder[0]) * 1000.0
                    if first_audio_ms is None:
                        first_audio_ms = (now - t_pipeline) * 1000.0 + (stt_ms or 0.0)
                    all_audio_bytes.extend(raw)
                    await audio_out_queue.put({
                        "type": "audio",
                        "index": idx_chunk,
                        "mime": "audio/mpeg",
                        "b64": base64.b64encode(raw).decode("ascii"),
                        "first": idx_chunk == 0,
                    })
                    idx_chunk += 1
            except sarvam.SarvamAPIError as exc:
                await audio_out_queue.put({"type": "tts_error", "detail": str(exc)})
        if tts_t0_holder:
            tts_total_ms = (time.perf_counter() - tts_t0_holder[0]) * 1000.0
        await audio_out_queue.put(None)

    async def llm_producer() -> None:
        nonlocal llm_ttft_ms, llm_total_ms
        try:
            async for tok in sarvam.async_chat_stream(
                SYSTEM,
                f"CONTEXT:\n{context}\n\nQUESTION: {question}",
                model=model,
                history=history,
            ):
                if llm_ttft_ms is None:
                    llm_ttft_ms = (time.perf_counter() - llm_t0) * 1000.0
                full_tokens.append(tok)
                for sent in sent_buf.push(tok):
                    await tts_queue.put(sent)
                await audio_out_queue.put({"type": "token", "text": tok})
            for sent in sent_buf.flush():
                await tts_queue.put(sent)
        finally:
            llm_total_ms = (time.perf_counter() - llm_t0) * 1000.0
            await tts_queue.put(None)

    producer_task = asyncio.create_task(llm_producer())
    tts_task = asyncio.create_task(tts_worker())

    try:
        while True:
            item = await audio_out_queue.get()
            if item is None:
                break
            yield item
    finally:
        await asyncio.gather(producer_task, tts_task, return_exceptions=False)

    ans_text = sarvam.strip_citations_for_display("".join(full_tokens).strip())
    _record_turn(session_id, question, ans_text)

    if use_answer_cache and ans_text and not sarvam.is_mock():
        _cache_set(question, model, {
            "answer": ans_text,
            "audio_b64": base64.b64encode(bytes(all_audio_bytes)).decode("ascii") if all_audio_bytes else "",
        })

    total_ms = (time.perf_counter() - t_pipeline) * 1000.0 + (stt_ms or 0.0)
    if first_audio_ms is None:
        first_audio_ms = total_ms

    yield {
        "type": "done",
        "answer": ans_text,
        "cache_hit": False,
        "model": model,
        "session_turns": len(_MEMORY[session_id]) // 2 if session_id else 0,
        "latency_ms": {
            **({"stt": round(stt_ms, 1)} if stt_ms is not None else {}),
            "retrieval": round(ret_ms, 2),
            "llm_ttft": round(llm_ttft_ms if llm_ttft_ms is not None else llm_total_ms, 1),
            "llm_total": round(llm_total_ms, 1),
            "tts_first_byte": round(tts_first_byte_ms or 0.0, 1),
            "tts_total": round(tts_total_ms, 1),
            "first_audio": round(first_audio_ms, 1),
            "total": round(total_ms, 1),
        },
        "est_cost_inr": sarvam.est_cost_inr(
            audio_seconds=audio_secs,
            tts_chars=len(sarvam.strip_citations_for_tts(ans_text)),
        ),
    }


async def run_voice_stream_metrics(
    audio_bytes: bytes,
    *,
    filename: str = "q.wav",
    content_type: str = "audio/wav",
    model_override: str | None = None,
    use_tts_cache: bool = False,
    use_answer_cache: bool = False,
) -> dict:
    """Execute the full streaming voice pipeline and return timing metrics."""
    stt = await sarvam.async_transcribe(
        audio_bytes,
        filename=filename,
        language_code="unknown",
        mode="codemix",
        content_type=content_type,
    )
    transcript = (stt.get("transcript") or "").strip()
    detected = sarvam.infer_indic_lang(transcript, stt.get("language_code") or "en-IN")
    stt_ms = float(stt["latency_ms"])
    done_ev: dict = {}
    async for ev in _stream_answer_events(
        transcript,
        detected,
        session_id="",
        stt_ms=stt_ms,
        transcript=transcript,
        audio_secs=max(len(audio_bytes) / 32000.0, 0.5),
        model_override=model_override,
        use_tts_cache=use_tts_cache,
        use_answer_cache=use_answer_cache,
    ):
        if ev["type"] == "done":
            done_ev = ev
    lat = done_ev.get("latency_ms") or {}
    return {
        "detected": detected,
        "stt_ms": stt_ms,
        "retrieval_ms": float(lat.get("retrieval", 0.0)),
        "llm_ttft_ms": float(lat.get("llm_ttft", 0.0)),
        "llm_total_ms": float(lat.get("llm_total", 0.0)),
        "tts_first_byte_ms": float(lat.get("tts_first_byte", 0.0)),
        "tts_total_ms": float(lat.get("tts_total", 0.0)),
        "first_audio_ms": float(lat.get("first_audio", 0.0)),
        "total_ms": float(lat.get("total", 0.0)),
        "answer_len": len(done_ev.get("answer", "")),
        "cache_hit": bool(done_ev.get("cache_hit")),
    }


# ---------------- Routes ----------------

@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "chunks": index.n,
        "retrieval_mode": index.mode,
        "chat_model": sarvam.get_chat_model(),
        "streaming": True,
        "mock_mode": sarvam.is_mock(),
        "cache_entries": len(_ANSWER_CACHE),
    }


class TextQ(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    language_code: str = "en-IN"
    session_id: str = "default"
    use_tts: bool = True


@app.post("/ask-text-stream")
async def ask_text_stream(request: Request, q: TextQ):
    _check_rate_limit(request)
    clean_q = q.question.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    lang = _resolve_text_lang(clean_q, q.language_code)

    async def gen() -> AsyncIterator[bytes]:
        try:
            async for ev in _stream_answer_events(clean_q, lang, session_id=q.session_id):
                yield _ndjson(ev)
        except sarvam.SarvamAPIError as exc:
            yield _ndjson({"type": "error", "detail": str(exc)})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/ask-stream")
async def ask_stream(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form("default"),
):
    _check_rate_limit(request)
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 5 MB).")

    async def gen() -> AsyncIterator[bytes]:
        try:
            yield _ndjson({"type": "status", "stage": "transcribing"})
            stt = await sarvam.async_transcribe(
                audio,
                filename=file.filename or "q.wav",
                content_type=file.content_type or "audio/wav",
            )
            transcript = (stt.get("transcript") or "").strip()
            detected = sarvam.infer_indic_lang(transcript, stt.get("language_code") or "en-IN")
            audio_secs = max(len(audio) / 32000.0, 0.5)
            async for ev in _stream_answer_events(
                transcript,
                detected,
                session_id=session_id,
                stt_ms=float(stt["latency_ms"]),
                transcript=transcript,
                audio_secs=audio_secs,
            ):
                yield _ndjson(ev)
        except sarvam.SarvamAPIError as exc:
            yield _ndjson({"type": "error", "detail": str(exc)})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


# ---------------- Legacy non-streaming JSON routes (kept for compatibility) ----------------

def answer(
    question: str,
    lang: str = "en-IN",
    *,
    session_id: str = "default",
    use_tts: bool = True,
) -> dict:
    clean_q = (question or "").strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    hits, context, ret_ms, expanded_q = _build_context(clean_q)
    history = _get_history(session_id)

    try:
        llm = sarvam.chat(
            SYSTEM,
            f"CONTEXT:\n{context}\n\nQUESTION: {clean_q}",
            history=history,
        )
    except sarvam.SarvamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    ans_text = sarvam.strip_citations_for_display(llm["text"])
    _record_turn(session_id, clean_q, ans_text)

    tts_lang = _resolve_text_lang(clean_q, lang)
    tts = {"audio_b64": "", "latency_ms": 0, "cached": False}
    if use_tts:
        try:
            tts = sarvam.synthesize(ans_text, language_code=tts_lang)
        except sarvam.SarvamAPIError as exc:
            tts = {"audio_b64": "", "latency_ms": 0, "cached": False, "error": str(exc)}

    tokens = int((llm.get("usage") or {}).get("total_tokens", 0) or 0)
    cost = sarvam.est_cost_inr(
        audio_seconds=0.0,
        tts_chars=0 if tts.get("cached") else len(ans_text) if use_tts else 0,
        llm_tokens=tokens,
    )

    return {
        "question": clean_q,
        "expanded_query": expanded_q,
        "answer": ans_text,
        "citations": hits,
        "audio_b64": tts["audio_b64"],
        "detected_language": tts_lang,
        "latency_ms": {
            "retrieval": round(ret_ms, 2),
            "llm": llm["latency_ms"],
            "tts": tts["latency_ms"],
        },
        "tts_cached": bool(tts.get("cached")),
        "est_cost_inr": cost,
        "retrieval_mode": index.mode,
        "model": sarvam.get_chat_model(),
        "mock": sarvam.is_mock(),
        "session_turns": len(_MEMORY[session_id]) // 2 if session_id else 0,
    }


@app.post("/ask-text")
def ask_text(request: Request, q: TextQ):
    _check_rate_limit(request)
    lang = _resolve_text_lang(q.question, q.language_code)
    return answer(q.question, lang, session_id=q.session_id, use_tts=q.use_tts)


@app.post("/reset-session")
def reset_session(session_id: str = Form("default")):
    _clear_session(session_id)
    return {"ok": True, "session_id": session_id}


@app.post("/ask")
async def ask(
    request: Request,
    file: UploadFile = File(...),
    session_id: str = Form("default"),
):
    _check_rate_limit(request)
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 5 MB).")

    try:
        stt = await sarvam.async_transcribe(
            audio,
            filename=file.filename or "q.wav",
            content_type=file.content_type or "audio/wav",
        )
    except sarvam.SarvamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    transcript = stt.get("transcript", "").strip()
    detected = stt.get("language_code") or "en-IN"
    out = answer(transcript, detected, session_id=session_id, use_tts=True)
    out["transcript"] = transcript
    out["detected_language"] = detected
    out["latency_ms"]["stt"] = stt["latency_ms"]

    audio_secs = max(len(audio) / 32000.0, 0.5)
    out["est_cost_inr"] = sarvam.est_cost_inr(
        audio_seconds=audio_secs,
        tts_chars=0 if out.get("tts_cached") else len(out["answer"]),
    )
    return out
