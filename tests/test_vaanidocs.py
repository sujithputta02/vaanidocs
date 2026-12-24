"""Pytest suite for VaaniDocs (retrieval, expansion, cost, client, API, PDF ingest)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import main, sarvam_client as sarvam  # noqa: E402
from app.query_expand import expand  # noqa: E402
from app.retrieval import Index, _normalize_scores  # noqa: E402
from scripts import ingest_pdf  # noqa: E402


# ---------- Query expansion ----------

def test_expand_english_unchanged():
    q = "What is the hostel gate timing?"
    assert expand(q) == q


def test_expand_tenglish_adds_english_terms():
    out = expand("Exam fees last date eppudu?")
    assert "when" in out
    assert "last date" in out


def test_expand_hinglish_adds_english_terms():
    out = expand("Mess me nashta kitne baje milta hai?")
    assert "breakfast" in out
    assert "how many" in out
    assert "time" in out


def test_expand_deduplicates_repeated_terms():
    out = expand("eppudu eppudu?")
    # Should append the synonym group only once.
    assert out.count("timing") == 1


# ---------- Retrieval ----------

def test_index_loads_all_docs_and_finds_sources():
    idx = Index(enable_embeddings=False)
    assert idx.n > 0
    assert idx.mode == "bm25"

    hits_exam = idx.search(expand("Exam fees last date eppudu?"), k=4)
    assert any(h["source"] == "sample-college-rules.md" for h in hits_exam)

    hits_mess = idx.search(expand("Mess me nashta kitne baje?"), k=4)
    assert any(h["source"] == "hostel-mess.md" for h in hits_mess)

    hits_place = idx.search(expand("placement registration CGPA deadline"), k=4)
    assert any(h["source"] == "placement-cell.md" for h in hits_place)

    hits_reval = idx.search(expand("revaluation fee per subject"), k=4)
    assert any(h["source"] == "exam-notifications.md" for h in hits_reval)


def test_index_empty_query():
    idx = Index(enable_embeddings=False)
    assert idx.search("   ") == []


def test_normalize_scores():
    assert _normalize_scores([]) == []
    assert _normalize_scores([0.0, 0.0]) == [0.0, 0.0]
    assert _normalize_scores([5.0, 5.0]) == [1.0, 1.0]
    norm = _normalize_scores([2.0, 6.0, 10.0])
    assert norm == [0.0, 0.5, 1.0]


# ---------- Cost estimation ----------

def test_est_cost_inr_calculation():
    # 60s STT (0.49) + 1000 chars TTS (3.00) + 1000 tokens LLM (0.05) = 3.54
    assert sarvam.est_cost_inr(60.0, 1000, 1000) == 3.54
    assert sarvam.est_cost_inr(0.0, 0, 0) == 0.0
    assert sarvam.est_cost_inr(-5.0, -100, -50) == 0.0


# ---------- Sarvam client (mocked HTTP) ----------

def test_chat_sends_both_auth_headers(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-secret-key-xyz")
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "choices": [{"message": {"content": "15 January 2027 [sample-college-rules.md]"}}],
        "usage": {"total_tokens": 120},
    }
    with patch("app.sarvam_client.httpx.post", return_value=fake_resp) as mock_post:
        out = sarvam.chat("sys", "user", model="sarvam-105b", history=[{"role": "user", "content": "hi"}])
    assert "15 January 2027" in out["text"]
    headers = mock_post.call_args.kwargs["headers"]
    assert headers["api-subscription-key"] == "test-secret-key-xyz"
    assert headers["Authorization"] == "Bearer test-secret-key-xyz"
    body = mock_post.call_args.kwargs["json"]
    assert body["model"] == "sarvam-105b"
    assert len(body["messages"]) == 3  # system + 1 history + user


def test_http_403_redacts_key_and_raises(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "super-secret-value")
    fake_resp = MagicMock()
    fake_resp.status_code = 403
    fake_resp.text = '{"error": {"message": "Invalid key super-secret-value"}}'
    with patch("app.sarvam_client.httpx.post", return_value=fake_resp):
        with pytest.raises(sarvam.SarvamAPIError) as exc_info:
            sarvam.transcribe(b"audio", "q.wav")
    assert exc_info.value.status_code == 403
    assert "super-secret-value" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)


def test_tts_uses_disk_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.setattr(sarvam, "CACHE_DIR", tmp_path)
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"audios": ["UklGRg=="]}
    with patch("app.sarvam_client.httpx.post", return_value=fake_resp) as mock_post:
        first = sarvam.synthesize("hello", language_code="en-IN", speaker="shubh")
        second = sarvam.synthesize("hello", language_code="en-IN", speaker="shubh")
    assert first["cached"] is False
    assert first["audio_b64"] == "UklGRg=="
    assert second["cached"] is True
    assert second["audio_b64"] == "UklGRg=="
    assert mock_post.call_count == 1


# ---------- API routes (Sarvam mocked) ----------

def test_health_route():
    client = TestClient(main.app)
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["chunks"] > 0
    assert data["retrieval_mode"] in ("bm25", "hybrid")


def test_ask_text_route_and_memory():
    client = TestClient(main.app)
    sid = "pytest-mem-session"
    client.post("/reset-session", data={"session_id": sid})

    with patch("app.main.sarvam.chat", return_value={"text": "15 Jan [sample-college-rules.md]", "usage": {"total_tokens": 50}, "latency_ms": 120}) as m_chat, \
         patch("app.main.sarvam.synthesize", return_value={"audio_b64": "AAAA", "latency_ms": 80, "cached": False}):
        for i in range(4):
            r = client.post("/ask-text", json={"question": f"Exam fees q{i} eppudu?", "language_code": "te-IN", "session_id": sid})
            assert r.status_code == 200
            body = r.json()
            assert body["detected_language"] == "te-IN"
            assert body["audio_b64"] == "AAAA"
            assert body["citations"]
            assert body["latency_ms"]["llm"] == 120
            assert body["latency_ms"]["tts"] == 80
            assert body["est_cost_inr"] > 0
            assert body["session_turns"] <= 3
        # On 4th call, history passed to chat should be capped at last 3 turns (6 messages).
        last_history = m_chat.call_args.kwargs["history"]
        assert len(last_history) == 6

    client.post("/reset-session", data={"session_id": sid})


def test_ask_text_empty_rejected():
    client = TestClient(main.app)
    r = client.post("/ask-text", json={"question": "   "})
    assert r.status_code == 400


def test_ask_audio_route_mocked():
    client = TestClient(main.app)
    with patch("app.main.sarvam.async_transcribe", return_value={"transcript": "Hostel gate kitne baje band hota hai?", "language_code": "hi-IN", "latency_ms": 210}), \
         patch("app.main.sarvam.chat", return_value={"text": "10:30 PM [sample-college-rules.md]", "usage": {"total_tokens": 40}, "latency_ms": 150}), \
         patch("app.main.sarvam.synthesize", return_value={"audio_b64": "BBBB", "latency_ms": 95, "cached": False}):
        r = client.post("/ask", files={"file": ("q.webm", b"x" * 64000, "audio/webm")})
    assert r.status_code == 200
    d = r.json()
    assert d["transcript"] == "Hostel gate kitne baje band hota hai?"
    assert d["detected_language"] == "hi-IN"
    assert d["latency_ms"]["stt"] == 210
    assert d["est_cost_inr"] > 0


# ---------- PDF ingestion helpers ----------

def test_ingest_pdf_split_and_chunk():
    sample = "1. Attendance\n" + ("Students must maintain 75 percent attendance. " * 25) + "\n\nHOSTEL RULES\nGate closes at 10:30 PM."
    sections = ingest_pdf.split_into_sections(sample)
    assert len(sections) == 2
    assert sections[0][0] == "1. Attendance"
    assert sections[1][0] == "Hostel Rules"

    chunks = ingest_pdf.chunk_body(sections[0][1], max_chars=400)
    assert len(chunks) >= 2
    assert all(len(c) <= 400 for c in chunks)


# ---------- Streaming sentence buffer, citation stripping, cache, stream route ----------

def test_sentence_buffer_handles_decimals_and_splits():
    sb = sarvam.SentenceBuffer(min_chars=10)
    # Flushes sentence 1 immediately on terminal period without splitting at "9.0".
    assert sb.push("Minimum CGPA is 9.0 for full waiver.") == ["Minimum CGPA is 9.0 for full waiver."]
    assert sb.push(" Apply before 28 Feb. ") == ["Apply before 28 Feb."]
    assert sb.push("Gate closes at 10:30 PM") == []
    assert sb.flush() == ["Gate closes at 10:30 PM"]


def test_strip_citations_for_tts():
    assert sarvam.strip_citations_for_tts("15 January 2027. [sample-college-rules.md]") == "15 January 2027."
    assert sarvam.strip_citations_for_tts("Not in docs. [none]") == "Not in docs."


def test_answer_cache_normalization():
    main._ANSWER_CACHE.clear()
    main._cache_set("Exam fees last date eppudu?", "sarvam-105b-conversations", {"answer": "15 Jan", "audio_b64": ""})
    hit = main._cache_get("  exam fees last date eppudu  ", "sarvam-105b-conversations")
    assert hit is not None
    assert hit["answer"] == "15 Jan"
    assert main._cache_get("exam fees last date eppudu", "sarvam-105b") is None
    main._ANSWER_CACHE.clear()


def test_ask_text_stream_route_ndjson():
    import json

    async def fake_llm(*args, **kwargs):
        for tok in ("Hostel gate closes at 10:30 PM. ", "[sample-college-rules.md]"):
            yield tok

    async def fake_tts(*args, **kwargs):
        yield b"FAKE_MP3_BYTES"

    client = TestClient(main.app)
    with patch("app.main.sarvam.async_chat_stream", side_effect=fake_llm), \
         patch("app.main.sarvam.async_synthesize_stream", side_effect=fake_tts):
        r = client.post(
            "/ask-text-stream",
            json={"question": "Hostel gate close time?", "language_code": "en-IN", "session_id": "stream-test"},
        )
    assert r.status_code == 200
    events = [json.loads(line) for line in r.text.strip().splitlines() if line.strip()]
    types = [e["type"] for e in events]
    assert "meta" in types
    assert "token" in types
    assert "audio" in types
    assert types[-1] == "done"
    done = events[-1]
    assert done["latency_ms"]["first_audio"] >= 0
    client.post("/reset-session", data={"session_id": "stream-test"})


# ---------- Kanglish glossary, Indic script fallback & eval normalization ----------

def test_expand_kanglish_adds_english_terms():
    out = expand("Exam fees katbeku last date yavaga, fine illa de?")
    assert "pay fee" in out
    assert "when" in out
    assert "not" in out
    assert "available" in expand("Library nalli eshtu books sigutte?")
    assert "time" in expand("Hostel gate eshtu gantege close aagutte?")


def test_infer_indic_lang_fixes_codemix_en_in():
    assert sarvam.infer_indic_lang("Attendance ಎಷ್ಟು percent ಬೇಕು?", "en-IN") == "kn-IN"
    assert sarvam.infer_indic_lang("Exam fees ఎప్పుడు?", "en-IN") == "te-IN"
    assert sarvam.infer_indic_lang("Hostel gate कितने बजे?", "en-IN") == "hi-IN"
    assert sarvam.infer_indic_lang("Hostel gate close time?", "en-IN") == "en-IN"
    assert sarvam.infer_indic_lang("already detected", "kn-IN") == "kn-IN"


def test_strip_citations_skips_punctuation_only():
    assert sarvam.strip_citations_for_tts("[sample-college-rules.md] ...") == ""
    assert sarvam.strip_citations_for_tts("  . !  ") == ""


def test_eval_normalized_kannada_numbers():
    from eval.run_eval import _fact_present

    assert _fact_present("four books", "Library nalli naalku books sigutte", normalized=True)
    assert _fact_present("CGPA above 9.0", "CGPA 9.0 mele irabeku", normalized=True)
    assert _fact_present("seven days", "eelu dina modalu", normalized=True)
    assert not _fact_present("four books", "Library nalli eradu books", normalized=True)


# ---------- Abuse protection, display citation stripping & typed lang detection ----------

def test_strip_citations_for_display():
    assert sarvam.strip_citations_for_display("15 Jan 2027. [sample-college-rules.md] [none]") == "15 Jan 2027."
    assert sarvam.strip_citations_for_display("No info found. [none]") == "No info found."


def test_infer_lang_from_text_cues():
    from app.query_expand import infer_lang_from_text

    assert infer_lang_from_text("Exam fees katbeku last date yavaga, fine illa de?") == "kn-IN"
    assert infer_lang_from_text("Exam fees last date eppudu fine lekunda?") == "te-IN"
    assert infer_lang_from_text("Hostel gate kitne baje band hota hai?") == "hi-IN"
    assert infer_lang_from_text("What is the hostel gate closing time?") == "en-IN"
    assert infer_lang_from_text("Attendance ಎಷ್ಟು percent ಬೇಕು?") == "kn-IN"


def test_typed_kanglish_question_uses_kn_in_when_default_en_in():
    main._RATE_BUCKETS.clear()
    client = TestClient(main.app)
    with patch("app.main.sarvam.chat", return_value={"text": "15 Jan 2027 [sample-college-rules.md] [none]", "usage": {"total_tokens": 20}, "latency_ms": 100}), \
         patch("app.main.sarvam.synthesize", return_value={"audio_b64": "", "latency_ms": 0, "cached": False}) as m_tts:
        r = client.post("/ask-text", json={"question": "Exam fees katbeku last date yavaga, fine illa de?", "language_code": "en-IN"})
    assert r.status_code == 200
    body = r.json()
    assert body["detected_language"] == "kn-IN"
    assert "[none]" not in body["answer"]
    assert "[sample-college-rules.md]" not in body["answer"]
    assert m_tts.call_args.kwargs["language_code"] == "kn-IN"
    main._RATE_BUCKETS.clear()


def test_rate_limit_returns_429():
    main._RATE_BUCKETS.clear()
    client = TestClient(main.app)
    with patch("app.main.sarvam.chat", return_value={"text": "ok [sample-college-rules.md]", "usage": {"total_tokens": 1}, "latency_ms": 1}), \
         patch("app.main.sarvam.synthesize", return_value={"audio_b64": "", "latency_ms": 0, "cached": False}):
        for i in range(10):
            r = client.post("/ask-text", json={"question": f"hi {i}"})
            assert r.status_code == 200
        blocked = client.post("/ask-text", json={"question": "one too many"})
        assert blocked.status_code == 429
        assert "Rate limit" in blocked.json()["detail"]
    main._RATE_BUCKETS.clear()


def test_oversize_audio_returns_413():
    main._RATE_BUCKETS.clear()
    client = TestClient(main.app)
    big = b"0" * (main.MAX_AUDIO_BYTES + 1)
    r = client.post("/ask", files={"file": ("big.wav", big, "audio/wav")})
    assert r.status_code == 413
    r2 = client.post("/ask-stream", files={"file": ("big.wav", big, "audio/wav")})
    assert r2.status_code == 413
    main._RATE_BUCKETS.clear()


def test_oversize_question_returns_422():
    main._RATE_BUCKETS.clear()
    client = TestClient(main.app)
    r = client.post("/ask-text", json={"question": "a" * 501})
    assert r.status_code == 422
    main._RATE_BUCKETS.clear()
