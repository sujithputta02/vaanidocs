"""Hybrid BM25 + optional dense embedding retrieval over docs/*.md.

By default this runs dependency-free BM25 (fast cold start, fits in Render's
512 MB free tier). When `sentence-transformers` and `numpy` are installed
(and `DISABLE_EMBEDDINGS` is not set to "1"), it automatically enables hybrid
retrieval combining min-max normalized BM25 and cosine similarity scores
with a 0.5 / 0.5 weight.

Chunks are parsed by heading/paragraph while preserving the parent heading
and source filename for accurate citations.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
TOK = re.compile(r"[a-z0-9\u0900-\u097F\u0C00-\u0C7F]+")
SOURCE_COMMENT_RE = re.compile(r"<!--\s*source:\s*([^|>]+)")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")


def _tokens(s: str) -> list[str]:
    return TOK.findall(s.lower())


def _normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    hi = max(scores)
    lo = min(scores)
    if hi <= 0:
        return [0.0 for _ in scores]
    if math.isclose(hi, lo):
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def _load_chunks(docs_dir: Path) -> list[dict]:
    chunks: list[dict] = []
    for p in sorted(docs_dir.glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        doc_title = ""
        section_heading = ""
        source_name = p.name

        for block in re.split(r"\n\s*\n", raw):
            block = block.strip()
            if not block:
                continue

            # Extract optional source comment from scripts/ingest_pdf.py
            m = SOURCE_COMMENT_RE.search(block)
            if m:
                block = re.sub(r"<!--.*?-->", "", block, flags=re.DOTALL).strip()
                if not block:
                    continue

            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines:
                continue

            # Track headings so body chunks carry section context
            body_lines: list[str] = []
            for ln in lines:
                if ln.startswith("# "):
                    doc_title = ln[2:].strip()
                elif ln.startswith("## "):
                    section_heading = ln[3:].strip()
                elif ln.startswith("### "):
                    section_heading = ln[4:].strip()
                else:
                    body_lines.append(ln)

            body = " ".join(body_lines).strip()
            if len(body) > 30:
                prefix = " > ".join(x for x in (doc_title, section_heading) if x)
                text = f"{prefix}: {body}" if prefix else body
                chunks.append(
                    {
                        "source": source_name,
                        "heading": section_heading or doc_title or source_name,
                        "text": text,
                        "tf": Counter(_tokens(text)),
                    }
                )
    return chunks


class Index:
    def __init__(
        self,
        docs_dir: Path | None = None,
        enable_embeddings: bool | None = None,
        bm25_weight: float = 0.5,
        embed_weight: float = 0.5,
    ) -> None:
        self.docs_dir = docs_dir or DOCS
        self.bm25_weight = bm25_weight
        self.embed_weight = embed_weight
        self.chunks = _load_chunks(self.docs_dir)
        self.n = len(self.chunks)
        self.avgdl = (
            sum(sum(c["tf"].values()) for c in self.chunks) / max(self.n, 1)
        )
        self.df: Counter[str] = Counter()
        for c in self.chunks:
            self.df.update(c["tf"].keys())

        # Optional dense embedding index
        self._embed_model = None
        self._doc_embeddings = None
        self._np = None
        self.mode = "bm25"

        want_embed = (
            enable_embeddings
            if enable_embeddings is not None
            else os.getenv("DISABLE_EMBEDDINGS", "0") != "1"
        )
        if want_embed and self.n > 0:
            self._try_init_embeddings()

    def _try_init_embeddings(self) -> None:
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(DEFAULT_EMBED_MODEL)
            texts = [c["text"] for c in self.chunks]
            vecs = model.encode(texts, normalize_embeddings=True)
            self._np = np
            self._embed_model = model
            self._doc_embeddings = np.asarray(vecs, dtype=np.float32)
            self.mode = "hybrid"
        except Exception:
            # Keep lightweight BM25-only mode when optional ML deps are absent.
            self._embed_model = None
            self._doc_embeddings = None
            self._np = None
            self.mode = "bm25"

    def _bm25_scores(self, query: str) -> list[float]:
        q = _tokens(query)
        scores: list[float] = []
        for c in self.chunks:
            dl = sum(c["tf"].values()) or 1
            score = 0.0
            for term in q:
                if term not in c["tf"]:
                    continue
                idf = math.log(
                    1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5)
                )
                tf = c["tf"][term]
                score += (
                    idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / self.avgdl))
                )
            scores.append(score)
        return scores

    def _embed_scores(self, query: str) -> list[float] | None:
        if self._embed_model is None or self._doc_embeddings is None or self._np is None:
            return None
        q_vec = self._embed_model.encode([query], normalize_embeddings=True)
        q_vec = self._np.asarray(q_vec, dtype=self._np.float32)[0]
        sims = self._doc_embeddings @ q_vec
        return [float(max(0.0, s)) for s in sims]

    def search(self, query: str, k: int = 4) -> list[dict]:
        if self.n == 0 or not query.strip():
            return []

        bm25_raw = self._bm25_scores(query)
        emb_raw = self._embed_scores(query)

        if emb_raw is not None:
            bm25_norm = _normalize_scores(bm25_raw)
            emb_norm = _normalize_scores(emb_raw)
            combined = [
                self.bm25_weight * b + self.embed_weight * e
                for b, e in zip(bm25_norm, emb_norm)
            ]
        else:
            combined = bm25_raw

        scored = []
        for c, raw_b, score in zip(self.chunks, bm25_raw, combined):
            if score > 0:
                item = {
                    "source": c["source"],
                    "heading": c["heading"],
                    "text": c["text"],
                    "score": round(score, 3),
                }
                if emb_raw is not None:
                    item["bm25_score"] = round(raw_b, 3)
                scored.append(item)

        return sorted(scored, key=lambda x: -x["score"])[:k]
