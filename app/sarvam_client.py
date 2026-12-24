"""Sarvam AI REST + streaming client with async keep-alive pooling.

Docs: https://docs.sarvam.ai
Auth:
- Voice endpoints (/speech-to-text, /text-to-speech, /text-to-speech/stream,
  /translate) use `api-subscription-key`.
- Chat (/v1/chat/completions) accepts both `api-subscription-key` and
  `Authorization: Bearer <key>`.
- Auth errors return HTTP 403, not 401.

SARVAM_API_KEY is read ONLY from the environment / `.env` and is never
hardcoded, logged, printed, or committed.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib
import json
import os
import re
import time
from pathlib import Path
from typing import AsyncIterator

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE = "https://api.sarvam.ai"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "tts"
DEFAULT_TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "shubh")
DEFAULT_CHAT_MODEL = os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b-conversations")

# Public indicative pricing (INR) for per-query cost display only.
PRICE = {
    "stt_per_min": 0.49,
    "tts_per_1k_chars": 3.00,
    "llm_per_1k_tokens": 0.05,
}

# Per-loop AsyncClient pool for TLS keep-alive reuse without cross-loop errors.
_ASYNC_CLIENTS: dict[int, httpx.AsyncClient] = {}


class SarvamAPIError(RuntimeError):
    """Raised on non-2xx Sarvam API responses with sanitized details."""

    def __init__(self, status_code: int, endpoint: str, detail: str) -> None:
        self.status_code = status_code
        self.endpoint = endpoint
        self.detail = detail
        super().__init__(f"Sarvam API error ({status_code}) on {endpoint}: {detail}")


def _get_key() -> str:
    return os.getenv("SARVAM_API_KEY", "").strip()


def is_mock() -> bool:
    return not _get_key()


def get_chat_model(override: str | None = None) -> str:
    return (override or os.getenv("SARVAM_CHAT_MODEL") or DEFAULT_CHAT_MODEL).strip()


# Backwards-compatible module attributes refreshed at import time.
KEY = _get_key()
MOCK = is_mock()


def _sanitize(text: str) -> str:
    k = _get_key()
    out = (text or "").strip()
    if k and k in out:
        out = out.replace(k, "[REDACTED]")
    return out[:300]


def _headers(json_ct: bool = True, include_bearer: bool = False) -> dict[str, str]:
    k = _get_key()
    h = {"api-subscription-key": k}
    if include_bearer:
        h["Authorization"] = f"Bearer {k}"
    if json_ct:
        h["Content-Type"] = "application/json"
    return h


def _raise_for_sarvam_status(status_code: int, endpoint: str, raw_body: str) -> None:
    if status_code < 400:
        return
    code_hint = raw_body
    try:
        payload = json.loads(raw_body)
        if isinstance(payload, dict):
            err = payload.get("error") or payload
            if isinstance(err, dict):
                code_hint = str(err.get("code") or err.get("message") or err)
            else:
                code_hint = str(err)
    except Exception:
        pass
    detail = _sanitize(code_hint)
    if status_code == 403:
        detail = f"Forbidden (HTTP 403) — check SARVAM_API_KEY in .env ({detail})"
        print(f"[sarvam] {endpoint} status=403 {detail}")
        raise SarvamAPIError(403, endpoint, detail)
    print(f"[sarvam] {endpoint} status={status_code} {detail}")
    raise SarvamAPIError(status_code, endpoint, detail)


def get_async_client() -> httpx.AsyncClient:
    """Return a keep-alive httpx.AsyncClient bound to the current event loop."""
    loop = asyncio.get_running_loop()
    key = id(loop)
    client = _ASYNC_CLIENTS.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            base_url=BASE,
            timeout=httpx.Timeout(60.0, connect=10.0),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=60.0),
        )
        _ASYNC_CLIENTS[key] = client
    return client


async def warm_connections() -> bool:
    """Pre-warm TLS keep-alive connection to api.sarvam.ai (no paid API usage)."""
    if is_mock():
        return False
    try:
        client = get_async_client()
        await client.head("/", timeout=5.0)
        return True
    except Exception:
        return False


def _post_with_retry(
    endpoint: str,
    *,
    headers: dict[str, str],
    json_body: dict | None = None,
    files: dict | None = None,
    data: dict | None = None,
    timeout: float = 60.0,
    retries: int = 1,
) -> httpx.Response:
    url = f"{BASE}{endpoint}"
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = httpx.post(
                url,
                headers=headers,
                json=json_body,
                files=files,
                data=data,
                timeout=timeout,
            )
            if r.status_code >= 400:
                if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.5)
                    continue
                _raise_for_sarvam_status(r.status_code, endpoint, r.text)
            return r
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            print(f"[sarvam] {endpoint} transport error (attempt {attempt + 1}): {type(exc).__name__}")
            if attempt < retries:
                time.sleep(0.5)
                continue
            raise SarvamAPIError(502, endpoint, f"Network error: {type(exc).__name__}") from exc
    raise SarvamAPIError(502, endpoint, f"Request failed: {last_exc}")


# ---------------- Sync helpers (used by offline scripts/tests) ----------------

def transcribe(
    audio_bytes: bytes,
    filename: str = "q.wav",
    language_code: str = "unknown",
    mode: str = "codemix",
    content_type: str = "audio/wav",
) -> dict:
    """Saaras v3 ASR (sync). mode: transcribe|translate|verbatim|translit|codemix."""
    if is_mock():
        return {
            "transcript": "exam fees last date eppudu? (mock)",
            "language_code": "te-IN",
            "latency_ms": 0,
            "mock": True,
        }
    t0 = time.perf_counter()
    files = {"file": (filename, audio_bytes, content_type or "audio/wav")}
    data = {"model": "saaras:v3", "language_code": language_code, "mode": mode}
    r = _post_with_retry(
        "/speech-to-text",
        headers=_headers(json_ct=False),
        files=files,
        data=data,
        timeout=60,
    )
    out = r.json()
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return out


def _chat_payload(messages: list[dict[str, str]], model: str, stream: bool = False) -> dict:
    is_reasoning = model == "sarvam-105b"
    body: dict = {
        "model": model,
        "temperature": 0.2,
        "messages": messages,
        "stream": stream,
    }
    if is_reasoning:
        # Reasoning variant spends 800-1000+ reasoning tokens before content.
        body["max_tokens"] = 2500
        body["reasoning_effort"] = "low"
    else:
        # Conversational variant has reasoning disabled inherently -> much lower TTFT.
        body["max_tokens"] = 300
    return body


def chat(
    system: str,
    user: str,
    model: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> dict:
    """Sarvam chat completions (sync)."""
    if is_mock():
        return {
            "text": "Mock answer grounded in retrieved docs. Set SARVAM_API_KEY in .env for live responses.",
            "usage": {"total_tokens": 0},
            "latency_ms": 0,
            "mock": True,
        }
    chosen = get_chat_model(model)
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if history:
        for msg in history[-6:]:
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user})

    t0 = time.perf_counter()
    r = _post_with_retry(
        "/v1/chat/completions",
        headers=_headers(json_ct=True, include_bearer=True),
        json_body=_chat_payload(messages, chosen, stream=False),
        timeout=90,
    )
    out = r.json()
    msg = out["choices"][0]["message"]
    content = msg.get("content") or ""
    return {
        "text": content.strip(),
        "usage": out.get("usage", {}),
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "model": chosen,
    }


def _tts_cache_path(text: str, language_code: str, speaker: str, ext: str = "b64") -> Path:
    digest = hashlib.sha256(
        f"{language_code}|{speaker}|{ext}|{text}".encode("utf-8")
    ).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.{ext}"


def synthesize(
    text: str,
    language_code: str = "te-IN",
    speaker: str | None = None,
    use_cache: bool = True,
) -> dict:
    """Bulbul v3 TTS batch REST (sync). Returns base64 WAV in `audio_b64`."""
    if is_mock() or not text.strip():
        return {"audio_b64": "", "latency_ms": 0, "mock": is_mock(), "cached": False}

    spk = speaker or DEFAULT_TTS_SPEAKER
    clean = text[:1500]
    cache_path = _tts_cache_path(clean, language_code, spk, ext="b64")
    if use_cache and cache_path.exists():
        return {
            "audio_b64": cache_path.read_text(encoding="utf-8"),
            "latency_ms": 0,
            "cached": True,
        }

    t0 = time.perf_counter()
    r = _post_with_retry(
        "/text-to-speech",
        headers=_headers(json_ct=True),
        json_body={
            "model": "bulbul:v3",
            "text": clean,
            "target_language_code": language_code,
            "speaker": spk,
        },
        timeout=60,
    )
    audios = r.json().get("audios", [])
    audio_b64 = audios[0] if audios else ""
    if use_cache and audio_b64:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(audio_b64, encoding="utf-8")
    return {
        "audio_b64": audio_b64,
        "latency_ms": round((time.perf_counter() - t0) * 1000),
        "cached": False,
    }


def translate(
    text: str,
    source: str = "auto",
    target: str = "en-IN",
) -> dict:
    """Mayura v1 translation to normalise code-mixed queries before retrieval."""
    if is_mock():
        return {"text": text, "latency_ms": 0, "mock": True}
    t0 = time.perf_counter()
    r = _post_with_retry(
        "/translate",
        headers=_headers(json_ct=True),
        json_body={
            "input": text[:1000],
            "source_language_code": source,
            "target_language_code": target,
            "model": "mayura:v1",
        },
        timeout=30,
    )
    return {
        "text": r.json().get("translated_text", text),
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }


# ---------------- Async keep-alive + streaming APIs ----------------

async def async_transcribe(
    audio_bytes: bytes,
    filename: str = "q.wav",
    language_code: str = "unknown",
    mode: str = "codemix",
    content_type: str = "audio/wav",
) -> dict:
    """Async Saaras v3 ASR using keep-alive AsyncClient.

    If SARVAM_STT_STREAM=1, attempts the WebSocket prototype (`async_transcribe_ws`)
    and falls back to batch REST if the WS package or handshake is unavailable.
    """
    if is_mock():
        return {
            "transcript": "exam fees last date eppudu? (mock)",
            "language_code": "te-IN",
            "latency_ms": 0,
            "mock": True,
        }
    if os.getenv("SARVAM_STT_STREAM", "0") == "1":
        try:
            return await async_transcribe_ws(audio_bytes, language_code=language_code, mode=mode)
        except Exception as exc:
            print(f"[sarvam] WS STT fallback to batch: {type(exc).__name__}")

    t0 = time.perf_counter()
    client = get_async_client()
    files = {"file": (filename, audio_bytes, content_type or "audio/wav")}
    data = {"model": "saaras:v3", "language_code": language_code, "mode": mode}
    r = await client.post("/speech-to-text", headers=_headers(json_ct=False), files=files, data=data)
    _raise_for_sarvam_status(r.status_code, "/speech-to-text", r.text)
    out = r.json()
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return out


async def async_transcribe_ws(
    audio_bytes: bytes,
    language_code: str = "unknown",
    mode: str = "codemix",
    sample_rate: int = 16000,
) -> dict:
    """Prototype streaming STT over wss://api.sarvam.ai/speech-to-text/ws.

    Requires optional `websockets` package. Only used when SARVAM_STT_STREAM=1.
    Batch REST remains default because it needs no extra dependency and has
    consistent ~450 ms p50 latency for short 2-5 s questions.
    """
    websockets = importlib.import_module("websockets")  # optional dependency

    t0 = time.perf_counter()
    url = (
        f"wss://api.sarvam.ai/speech-to-text/ws"
        f"?model=saaras:v3&language-code={language_code}&mode={mode}&sample_rate={sample_rate}"
    )
    headers = {"api-subscription-key": _get_key()}
    async with websockets.connect(url, additional_headers=headers, open_timeout=10) as ws:
        b64 = base64.b64encode(audio_bytes).decode("ascii")
        await ws.send(json.dumps({
            "audio": {
                "data": b64,
                "sample_rate": str(sample_rate),
                "encoding": "audio/wav",
            }
        }))
        await ws.send(json.dumps({"type": "flush"}))
        raw = await asyncio.wait_for(ws.recv(), timeout=15)
        payload = json.loads(raw)
        data = payload.get("data") or {}
        return {
            "transcript": data.get("transcript", ""),
            "language_code": data.get("language_code") or language_code,
            "latency_ms": round((time.perf_counter() - t0) * 1000),
            "ws": True,
        }


async def async_chat_stream(
    system: str,
    user: str,
    model: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> AsyncIterator[str]:
    """Stream content tokens from /v1/chat/completions via SSE."""
    if is_mock():
        for tok in ("Mock answer ", "grounded in ", "retrieved docs. ", "[sample-college-rules.md]"):
            yield tok
        return

    chosen = get_chat_model(model)
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if history:
        for msg in history[-6:]:
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user})

    client = get_async_client()
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=_headers(json_ct=True, include_bearer=True),
        json=_chat_payload(messages, chosen, stream=True),
        timeout=httpx.Timeout(60.0, connect=10.0),
    ) as resp:
        if resp.status_code >= 400:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            _raise_for_sarvam_status(resp.status_code, "/v1/chat/completions", body)
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                yield content


async def async_synthesize_stream(
    text: str,
    language_code: str = "en-IN",
    speaker: str | None = None,
    use_cache: bool = True,
    codec: str = "mp3",
    sample_rate: int = 24000,
) -> AsyncIterator[bytes]:
    """Stream raw binary audio chunks from POST /text-to-speech/stream.

    Eliminates base64 overhead and lets playback begin on the very first byte.
    """
    clean = strip_citations_for_tts(text)[:1500]
    if is_mock() or not clean:
        return

    spk = speaker or DEFAULT_TTS_SPEAKER
    cache_path = _tts_cache_path(clean, language_code, spk, ext=codec)
    if use_cache and cache_path.exists():
        yield cache_path.read_bytes()
        return

    client = get_async_client()
    buf = bytearray()
    async with client.stream(
        "POST",
        "/text-to-speech/stream",
        headers=_headers(json_ct=True),
        json={
            "model": "bulbul:v3",
            "text": clean,
            "target_language_code": language_code,
            "speaker": spk,
            "output_audio_codec": codec,
            "speech_sample_rate": sample_rate,
        },
        timeout=httpx.Timeout(60.0, connect=10.0),
    ) as resp:
        if resp.status_code >= 400:
            body = (await resp.aread()).decode("utf-8", errors="replace")
            _raise_for_sarvam_status(resp.status_code, "/text-to-speech/stream", body)
        async for chunk in resp.aiter_bytes(chunk_size=4096):
            if chunk:
                if use_cache:
                    buf.extend(chunk)
                yield chunk

    if use_cache and buf:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(bytes(buf))


# ---------------- Sentence buffering & helpers ----------------

_SENT_END_RE = re.compile(r"([.!?।]+|\n)(?=\s|$)")
_CITATION_TAG_RE = re.compile(r"\s*\[[^\]]*\.md\]\s*|\s*\[none\]\s*", re.IGNORECASE)
_HAS_SPEAKABLE_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F\u0C00-\u0C7F\u0C80-\u0CFF]")


def strip_citations_for_display(text: str) -> str:
    """Remove inline/trailing [filename.md] and [none] tags from UI answer text."""
    return re.sub(r"\s{2,}", " ", _CITATION_TAG_RE.sub(" ", text or "")).strip()


def strip_citations_for_tts(text: str) -> str:
    """Remove trailing [filename.md] / [none] tags and skip punctuation-only chunks."""
    cleaned = strip_citations_for_display(text)
    if not _HAS_SPEAKABLE_RE.search(cleaned):
        return ""
    return cleaned


def infer_indic_lang(transcript: str, detected: str) -> str:
    """Correct close-call en-IN detections when codemix transcript has Indic script."""
    if detected and detected != "en-IN" and detected != "unknown":
        return detected
    if re.search(r"[\u0C80-\u0CFF]", transcript):
        return "kn-IN"
    if re.search(r"[\u0C00-\u0C7F]", transcript):
        return "te-IN"
    if re.search(r"[\u0900-\u097F]", transcript):
        return "hi-IN"
    return detected or "en-IN"


class SentenceBuffer:
    """Buffers streamed LLM tokens into speakable sentences as early as possible.

    Yields complete sentences immediately on terminal punctuation followed by
    whitespace (avoiding splits on decimals like `9.0` or times like `10:30`).
    """

    def __init__(self, min_chars: int = 12) -> None:
        self.buf = ""
        self.min_chars = min_chars

    def push(self, token: str) -> list[str]:
        self.buf += token
        out: list[str] = []
        while True:
            m = _SENT_END_RE.search(self.buf)
            if not m:
                break
            end_pos = m.end()
            cand = self.buf[:end_pos].strip()
            # Avoid flushing tiny fragments like "1." or "Dr."
            if len(cand) < self.min_chars:
                next_m = _SENT_END_RE.search(self.buf, end_pos)
                if not next_m:
                    break
                end_pos = next_m.end()
                cand = self.buf[:end_pos].strip()
            if cand:
                out.append(cand)
            self.buf = self.buf[end_pos:].lstrip()
        return out

    def flush(self) -> list[str]:
        rem = self.buf.strip()
        self.buf = ""
        return [rem] if rem else []


def est_cost_inr(
    audio_seconds: float = 0.0,
    tts_chars: int = 0,
    llm_tokens: int = 0,
) -> float:
    """Estimate per-query cost in INR using indicative public rates."""
    cost = (
        max(audio_seconds, 0.0) / 60.0 * PRICE["stt_per_min"]
        + max(tts_chars, 0) / 1000.0 * PRICE["tts_per_1k_chars"]
        + max(llm_tokens, 0) / 1000.0 * PRICE["llm_per_1k_tokens"]
    )
    return round(cost, 4)
