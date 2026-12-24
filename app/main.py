"""VaaniDocs FastAPI app — Indic Voice RAG on Sarvam AI."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import sarvam_client as sarvam
from .query_expand import expand
from .retrieval import Index

app = FastAPI(title="VaaniDocs — Indic Voice RAG on Sarvam")
index = Index()
STATIC = Path(__file__).resolve().parent.parent / "static"

# In-memory conversation memory: keeps last 3 turns (6 messages) per session.
MAX_TURNS = 3
_MEMORY: dict[str, deque[dict[str, str]]] = defaultdict(lambda: deque(maxlen=MAX_TURNS * 2))

SYSTEM = (
    "You are VaaniDocs, a concise voice assistant answering questions about "
    "college documents. Follow these rules strictly:\n"
    "1. Answer ONLY from the provided CONTEXT chunks. Never invent facts.\n"
    "2. If the answer is NOT in the CONTEXT, clearly say you do not have that "
    "information in the documents, in the user's language/mix, and do NOT guess.\n"
    "3. Reply in the same language mix as the question (English, Hinglish, "
    "Tenglish, Telugu, or Hindi).\n"
    "4. Keep the answer under 80 words — it will be spoken aloud via TTS.\n"
    "5. End with the source filename in square brackets, e.g. [hostel-mess.md]. "
    "If refusing, end with [none]."
)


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

    t0 = time.perf_counter()
    expanded_q = expand(clean_q)
    hits = index.search(expanded_q, k=4)
    retrieval_ms = round((time.perf_counter() - t0) * 1000)

    context = (
        "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
        if hits
        else "(no relevant document chunks found)"
    )
    history = _get_history(session_id)

    try:
        llm = sarvam.chat(
            SYSTEM,
            f"CONTEXT:\n{context}\n\nQUESTION: {clean_q}",
            history=history,
        )
    except sarvam.SarvamAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    ans_text = llm["text"]
    _record_turn(session_id, clean_q, ans_text)

    tts_lang = lang if lang and lang != "unknown" else "en-IN"
    tts = {"audio_b64": "", "latency_ms": 0, "cached": False}
    if use_tts:
        try:
            tts = sarvam.synthesize(ans_text, language_code=tts_lang)
        except sarvam.SarvamAPIError as exc:
            # Return grounded text even if TTS fails transiently.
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
            "retrieval": retrieval_ms,
            "llm": llm["latency_ms"],
            "tts": tts["latency_ms"],
        },
        "tts_cached": bool(tts.get("cached")),
        "est_cost_inr": cost,
        "retrieval_mode": index.mode,
        "mock": sarvam.is_mock(),
        "session_turns": len(_MEMORY[session_id]) // 2 if session_id else 0,
    }


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {
        "ok": True,
        "chunks": index.n,
        "retrieval_mode": index.mode,
        "mock_mode": sarvam.is_mock(),
    }


class TextQ(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    language_code: str = "en-IN"
    session_id: str = "default"
    use_tts: bool = True


@app.post("/ask-text")
def ask_text(q: TextQ):
    return answer(
        q.question,
        q.language_code,
        session_id=q.session_id,
        use_tts=q.use_tts,
    )


@app.post("/reset-session")
def reset_session(session_id: str = Form("default")):
    _clear_session(session_id)
    return {"ok": True, "session_id": session_id}


@app.post("/ask")
async def ask(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
):
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        stt = sarvam.transcribe(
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
