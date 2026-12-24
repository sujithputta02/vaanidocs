"""Convert PDFs dropped in docs/raw/ into heading-chunked Markdown in docs/.

Usage:
    python scripts/ingest_pdf.py                 # process all PDFs in docs/raw/
    python scripts/ingest_pdf.py docs/raw/a.pdf  # process a single PDF
    python scripts/ingest_pdf.py --max-chars 800 # custom chunk size

Chunks are split by detected section headings (numbered headings, ALL-CAPS
short lines, or markdown-style headings) and wrapped at max ~800 characters.
Every output file preserves the source PDF filename in frontmatter/comments
and per-section metadata so citations stay traceable.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "docs" / "raw"
DOCS_DIR = ROOT / "docs"

HEADING_PATTERNS = [
    re.compile(r"^#{1,4}\s+.+"),
    re.compile(r"^\d+(\.\d+)*[.)]?\s+[A-Z][A-Za-z0-9 ,/&()\-]{2,70}$"),
    re.compile(r"^[A-Z][A-Z0-9 ,/&()\-]{3,60}$"),
]


def is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80 or len(s) < 3:
        return False
    if s.endswith((".", ",", ";")):
        return False
    return any(p.match(s) for p in HEADING_PATTERNS)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Return list of (heading, body) pairs."""
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if current_lines and current_lines[-1] != "":
                current_lines.append("")
            continue
        if is_heading(line):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = re.sub(r"^#+\s*", "", line).strip().title() if line.isupper() else re.sub(r"^#+\s*", "", line).strip()
            current_lines = []
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_heading, body))
    return sections


def chunk_body(body: str, max_chars: int = 800) -> list[str]:
    """Split a section body into chunks of at most max_chars characters."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for para in paragraphs:
        # Handle single paragraphs longer than max_chars by splitting on sentences.
        if len(para) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            s_buf = ""
            for sent in sentences:
                if len(sent) > max_chars:
                    if s_buf:
                        chunks.append(s_buf)
                        s_buf = ""
                    for i in range(0, len(sent), max_chars):
                        chunks.append(sent[i : i + max_chars].strip())
                elif not s_buf:
                    s_buf = sent
                elif len(s_buf) + 1 + len(sent) <= max_chars:
                    s_buf = f"{s_buf} {sent}"
                else:
                    chunks.append(s_buf)
                    s_buf = sent
            if s_buf:
                chunks.append(s_buf)
            continue

        if not buf:
            buf = para
        elif len(buf) + 2 + len(para) <= max_chars:
            buf = f"{buf}\n\n{para}"
        else:
            chunks.append(buf)
            buf = para

    if buf:
        chunks.append(buf)
    return chunks


def pdf_to_markdown(pdf_path: Path, max_chars: int = 800) -> tuple[str, int]:
    """Extract PDF text and render heading-chunked Markdown.

    Returns (markdown_text, num_chunks).
    """
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        txt = clean_text(page.extract_text() or "")
        if txt:
            pages.append(txt)

    full_text = "\n\n".join(pages)
    if not full_text.strip():
        return "", 0

    sections = split_into_sections(full_text)
    title = pdf_path.stem.replace("-", " ").replace("_", " ").title()
    out_lines = [f"# {title}", "", f"<!-- source: {pdf_path.name} -->", ""]

    chunk_count = 0
    for heading, body in sections:
        parts = chunk_body(body, max_chars=max_chars)
        for idx, part in enumerate(parts, start=1):
            label = heading if len(parts) == 1 else f"{heading} (part {idx})"
            out_lines.append(f"## {label}")
            out_lines.append(f"<!-- source: {pdf_path.name} | chunk: {chunk_count + 1} -->")
            out_lines.append(part)
            out_lines.append("")
            chunk_count += 1

    return "\n".join(out_lines).strip() + "\n", chunk_count


def ingest_file(pdf_path: Path, out_dir: Path = DOCS_DIR, max_chars: int = 800) -> Path | None:
    md, n_chunks = pdf_to_markdown(pdf_path, max_chars=max_chars)
    if not md:
        print(f"[skip] {pdf_path.name}: no extractable text (scanned PDF?)")
        return None
    slug = re.sub(r"[^a-z0-9]+", "-", pdf_path.stem.lower()).strip("-") or "document"
    out_path = out_dir / f"{slug}.md"
    out_path.write_text(md, encoding="utf-8")
    print(f"[ok] {pdf_path.name} -> {out_path.name} ({n_chunks} chunks, max {max_chars} chars)")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest PDFs from docs/raw/ into chunked Markdown in docs/.")
    parser.add_argument("pdfs", nargs="*", help="Specific PDF file(s). Defaults to all PDFs in docs/raw/.")
    parser.add_argument("--out-dir", type=Path, default=DOCS_DIR, help="Output directory for .md files.")
    parser.add_argument("--max-chars", type=int, default=800, help="Maximum characters per chunk.")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    targets = [Path(p) for p in args.pdfs] if args.pdfs else sorted(RAW_DIR.glob("*.pdf"))
    if not targets:
        print(f"No PDF files found in {RAW_DIR}. Drop PDFs there and re-run.")
        return 0

    for pdf_path in targets:
        if not pdf_path.exists():
            print(f"[error] File not found: {pdf_path}", file=sys.stderr)
            return 1
        ingest_file(pdf_path, out_dir=args.out_dir, max_chars=args.max_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
