"""Thin Sarvam AI REST client. Docs: https://docs.sarvam.ai

Auth:
- Voice endpoints (/speech-to-text, /text-to-speech, /translate) use
  `api-subscription-key`.
- Chat (/v1/chat/completions) accepts both `api-subscription-key` and
  `Authorization: Bearer <key>`.
We send both headers on chat (and `api-subscription-key` everywhere) —
same key works for all. Auth failures return HTTP 403, not 401.

The API key is read ONLY from the environment / `.env` as SARVAM_API_KEY
and is never hardcoded, logged, printed, or committed.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE = "https://api.sarvam.ai"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "tts"
DEFAULT_TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "shubh")

# Public indicative pricing (INR) for per-query cost display only.
PRICE = {
    "stt_per_min": 0.49,
    "tts_per_1k_chars": 3.00,
    "llm_per_1k_tokens": 0.05,
}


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


# Backwards-compatible module attribute refreshed at import time.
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
                code_hint = ""
                try:
                    payload = r.json()
                    if isinstance(payload, dict):
                        err = payload.get("error") or payload
                        if isinstance(err, dict):
                            code_hint = str(err.get("code") or err.get("message") or err)
                        else:
                            code_hint = str(err)
                except Exception:
                    code_hint = r.text
                detail = _sanitize(code_hint)
                if r.status_code == 403:
                    detail = (
                        f"Forbidden (HTTP 403) — check SARVAM_API_KEY in .env "
                        f"({detail})"
                    )
                    print(f"[sarvam] {endpoint} status=403 {detail}")
                    raise SarvamAPIError(403, endpoint, detail)
                print(f"[sarvam] {endpoint} status={r.status_code} {detail}")
                # Retry once on transient server/rate errors.
                if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(0.6)
                    continue
                raise SarvamAPIError(r.status_code, endpoint, detail)
            return r
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            print(f"[sarvam] {endpoint} transport error (attempt {attempt + 1}): {type(exc).__name__}")
            if attempt < retries:
                time.sleep(0.6)
                continue
            raise SarvamAPIError(502, endpoint, f"Network error: {type(exc).__name__}") from exc
    raise SarvamAPIError(502, endpoint, f"Request failed: {last_exc}")


def transcribe(
    audio_bytes: bytes,
    filename: str = "q.wav",
    language_code: str = "unknown",
    mode: str = "codemix",
    content_type: str = "audio/wav",
) -> dict:
    """Saaras v3 ASR. mode: transcribe|translate|verbatim|translit|codemix."""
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


def chat(
    system: str,
    user: str,
    model: str = "sarvam-105b",
    history: list[dict[str, str]] | None = None,
) -> dict:
    """Sarvam-105B chat completions (OpenAI-compatible) with optional history."""
    if is_mock():
        return {
            "text": "Mock answer grounded in retrieved docs. Set SARVAM_API_KEY in .env for live Sarvam-105B responses.",
            "usage": {"total_tokens": 0},
            "latency_ms": 0,
            "mock": True,
        }
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if history:
        for msg in history[-6:]:  # last 3 user/assistant turns
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user})

    t0 = time.perf_counter()
    r = _post_with_retry(
        "/v1/chat/completions",
        headers=_headers(json_ct=True, include_bearer=True),
        json_body={
            "model": model,
            "temperature": 0.2,
            "max_tokens": 2500,
            "reasoning_effort": "low",
            "messages": messages,
        },
        timeout=90,
    )
    out = r.json()
    msg = out["choices"][0]["message"]
    content = msg.get("content") or ""
    return {
        "text": content.strip(),
        "usage": out.get("usage", {}),
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }


def _tts_cache_path(text: str, language_code: str, speaker: str) -> Path:
    digest = hashlib.sha256(
        f"{language_code}|{speaker}|{text}".encode("utf-8")
    ).hexdigest()[:24]
    return CACHE_DIR / f"{digest}.b64"


def synthesize(
    text: str,
    language_code: str = "te-IN",
    speaker: str | None = None,
    use_cache: bool = True,
) -> dict:
    """Bulbul v3 TTS. Returns base64 WAV in `audio_b64`, cached on disk."""
    if is_mock() or not text.strip():
        return {"audio_b64": "", "latency_ms": 0, "mock": is_mock(), "cached": False}

    spk = speaker or DEFAULT_TTS_SPEAKER
    clean = text[:1500]
    cache_path = _tts_cache_path(clean, language_code, spk)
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
