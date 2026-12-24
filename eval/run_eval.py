"""Retrieval + grounding + refusal eval for VaaniDocs.

Usage:
    python -m eval.run_eval          # fast offline retrieval eval (writes eval/results.md)
    python -m eval.run_eval --live   # also calls Sarvam-105B (caches answers to save credits)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import sarvam_client as sarvam  # noqa: E402
from app.main import SYSTEM  # noqa: E402
from app.query_expand import expand  # noqa: E402
from app.retrieval import Index  # noqa: E402

EVAL_DIR = Path(__file__).parent
CACHE_FILE = EVAL_DIR / ".live_cache.json"
RESULTS_FILE = EVAL_DIR / "results.md"

REFUSAL_MARKERS = (
    "do not have",
    "don't have",
    "not in the context",
    "not in the documents",
    "not mentioned",
    "cannot find",
    "no information",
    "nahi hai",
    "nahi mila",
    "ledu",
    "levu",
    "illa",
    "gottilla",
    "mahiti illa",
    "sigodilla",
    "ಇಲ್ಲ",
    "ಗೊತ್ತಿಲ್ಲ",
    "[none]",
)

# Number & comparison equivalents so natural code-mixed answers aren't miscounted.
TOKEN_EQUIV: dict[str, tuple[str, ...]] = {
    "one": ("1", "ondu", "ek", "okati", "ಒಂದು"),
    "two": ("2", "eradu", "do", "rendu", "ಎರಡು"),
    "three": ("3", "mooru", "teen", "moodu", "ಮೂರು"),
    "four": ("4", "naalku", "nalku", "chaar", "char", "naalugu", "ನಾಲ್ಕು"),
    "five": ("5", "aidu", "paanch", "aidu", "ಐದು"),
    "seven": ("7", "eelu", "elu", "saat", "edu", "ಏಳು"),
    "ten": ("10", "hattu", "das", "padi", "ಹತ್ತು"),
    "twelve": ("12", "hanneradu", "barah", "pannendu", "ಹನ್ನೆರಡು"),
    "fourteen": ("14", "hadinaalku", "chaudah", "padnalugu", "ಹದಿನಾಲ್ಕು"),
    "above": ("mele", "paina", "upar", "more than", ">", "ಮೇಲೆ"),
    "days": ("day", "dina", "dinagalu", "din", "rojulu", "roju", "ದಿನ"),
}


def _fact_present(expected_fact: str, text: str, normalized: bool = False) -> bool:
    hay = text.lower()
    tokens = [w.lower() for w in expected_fact.split() if len(w) > 1]
    if not tokens:
        return True
    check = tokens[:3]
    for t in check:
        if t in hay:
            continue
        if normalized and t in TOKEN_EQUIV:
            if any(alt in hay for alt in TOKEN_EQUIV[t]):
                continue
        return False
    return True


def _looks_like_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in REFUSAL_MARKERS)


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def run_eval(live: bool = False, write_md: bool = True) -> dict:
    rows = list(csv.DictReader((EVAL_DIR / "questions.csv").open(encoding="utf-8")))
    idx = Index()
    use_live = live and not sarvam.is_mock()
    cache = _load_cache() if use_live else {}

    answerable = [r for r in rows if r["expected_source"] != "UNANSWERABLE"]
    unanswerable = [r for r in rows if r["expected_source"] == "UNANSWERABLE"]

    hits = 0
    grounded = 0
    refusals_ok = 0
    retrieval_ms_list: list[float] = []
    llm_ms_list: list[float] = []
    by_lang: dict[str, dict[str, int]] = {}
    details: list[dict] = []

    for r in rows:
        q = r["question"]
        lang = r["lang"]
        expected_src = r["expected_source"]
        expected_fact = r["expected_fact"]
        is_unans = expected_src == "UNANSWERABLE"

        t0 = time.perf_counter()
        expanded = expand(q)
        top = idx.search(expanded, k=4)
        ret_ms = (time.perf_counter() - t0) * 1000
        retrieval_ms_list.append(ret_ms)

        by_lang.setdefault(lang, {"total": 0, "hit": 0, "grounded": 0, "unans": 0, "refusal_ok": 0})
        by_lang[lang]["total"] += 1

        llm_ans = ""
        llm_ms = 0.0
        if use_live:
            if q in cache:
                llm_ans = cache[q]["text"]
                llm_ms = float(cache[q].get("latency_ms", 0))
            else:
                ctx = "\n\n".join(f"[{h['source']}] {h['text']}" for h in top) or "(no hits)"
                resp = sarvam.chat(SYSTEM, f"CONTEXT:\n{ctx}\n\nQUESTION: {q}")
                llm_ans = resp["text"]
                llm_ms = float(resp["latency_ms"])
                cache[q] = {"text": llm_ans, "latency_ms": llm_ms}
                _save_cache(cache)
            llm_ms_list.append(llm_ms)

        if is_unans:
            by_lang[lang]["unans"] += 1
            if use_live:
                ref_ok = _looks_like_refusal(llm_ans)
            else:
                # Offline proxy: top BM25 score below 3.5 signals weak/missing match.
                top_score = top[0]["score"] if top else 0.0
                ref_ok = top_score < 3.5
            refusals_ok += int(ref_ok)
            by_lang[lang]["refusal_ok"] += int(ref_ok)
            status = f"refusal_ok={ref_ok} top_score={top[0]['score'] if top else 0.0}"
            print(f"{r['id']:>2} [{lang:<8}] UNANSWERABLE {status}  {q}")
            details.append({"id": r["id"], "lang": lang, "type": "unanswerable", "ok": ref_ok, "q": q, "note": status})
        else:
            hit = any(h["source"] == expected_src for h in top)
            fact_ok = any(_fact_present(expected_fact, h["text"], normalized=True) for h in top)
            if use_live:
                ans_grounded = hit and _fact_present(expected_fact, llm_ans, normalized=True)
            else:
                ans_grounded = hit and fact_ok
            hits += int(hit)
            grounded += int(ans_grounded)
            by_lang[lang]["hit"] += int(hit)
            by_lang[lang]["grounded"] += int(ans_grounded)
            print(f"{r['id']:>2} [{lang:<8}] hit={hit} grounded={ans_grounded}  {q}")
            details.append({
                "id": r["id"],
                "lang": lang,
                "type": "answerable",
                "hit": hit,
                "grounded": ans_grounded,
                "q": q,
                "expected_source": expected_src,
                "top_sources": [h["source"] for h in top],
            })

    n_ans = len(answerable)
    n_unans = len(unanswerable)
    med_ret_ms = round(statistics.median(retrieval_ms_list), 2) if retrieval_ms_list else 0.0
    med_llm_ms = round(statistics.median(llm_ms_list), 1) if llm_ms_list else None

    summary = {
        "date": dt.date.today().isoformat(),
        "mode": "live-llm" if use_live else "offline-retrieval",
        "retrieval_mode": idx.mode,
        "total_questions": len(rows),
        "answerable": n_ans,
        "unanswerable": n_unans,
        "hits": hits,
        "hit_rate": hits / max(n_ans, 1),
        "grounded": grounded,
        "grounded_rate": grounded / max(n_ans, 1),
        "refusals_ok": refusals_ok,
        "refusal_rate": refusals_ok / max(n_unans, 1),
        "median_retrieval_ms": med_ret_ms,
        "median_llm_ms": med_llm_ms,
        "by_lang": by_lang,
        "details": details,
    }

    print(f"\n=== Summary ({summary['mode']} | {summary['retrieval_mode']}) ===")
    print(f"Retrieval hit-rate:     {hits}/{n_ans} = {summary['hit_rate']:.0%}")
    print(f"Grounded-answer rate:   {grounded}/{n_ans} = {summary['grounded_rate']:.0%}")
    print(f"Refusal correctness:    {refusals_ok}/{n_unans} = {summary['refusal_rate']:.0%}")
    print(f"Median retrieval (ms):  {med_ret_ms}")
    if med_llm_ms is not None:
        print(f"Median LLM (ms):        {med_llm_ms}")
    for lang, stats in by_lang.items():
        ans_cnt = stats["total"] - stats["unans"]
        print(
            f"  {lang:<8}: hit={stats['hit']}/{ans_cnt} "
            f"grounded={stats['grounded']}/{ans_cnt} "
            f"refusal={stats['refusal_ok']}/{stats['unans']}"
        )

    if write_md:
        _write_results_md(summary)
    return summary


def _write_results_md(s: dict) -> None:
    lines = [
        "# VaaniDocs Evaluation Results",
        "",
        f"- **Date:** {s['date']}",
        f"- **Eval mode:** `{s['mode']}`",
        f"- **Retrieval backend:** `{s['retrieval_mode']}`",
        f"- **Questions:** {s['total_questions']} ({s['answerable']} answerable, {s['unanswerable']} unanswerable)",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Score | Value |",
        "|---|---:|---:|",
        f"| Retrieval hit-rate (top-4) | {s['hits']}/{s['answerable']} | {s['hit_rate']:.1%} |",
        f"| Grounded-answer rate | {s['grounded']}/{s['answerable']} | {s['grounded_rate']:.1%} |",
        f"| Refusal correctness | {s['refusals_ok']}/{s['unanswerable']} | {s['refusal_rate']:.1%} |",
        f"| Median retrieval latency | — | {s['median_retrieval_ms']} ms |",
    ]
    if s["median_llm_ms"] is not None:
        lines.append(f"| Median LLM latency (Sarvam-105B) | — | {s['median_llm_ms']} ms |")
    else:
        lines.append("| Median LLM latency (Sarvam-105B) | — | not measured (offline run) |")

    lines.extend([
        "",
        "## Breakdown by Language Mix",
        "",
        "| Language | Hit-rate | Grounded | Refusal |",
        "|---|---:|---:|---:|",
    ])
    for lang, st in s["by_lang"].items():
        ans_cnt = st["total"] - st["unans"]
        lines.append(
            f"| {lang} | {st['hit']}/{ans_cnt} | {st['grounded']}/{ans_cnt} | {st['refusal_ok']}/{st['unans']} |"
        )

    failures = [d for d in s["details"] if (d["type"] == "answerable" and not d["grounded"]) or (d["type"] == "unanswerable" and not d["ok"])]
    lines.extend(["", "## Failures / Notes", ""])
    if not failures:
        lines.append("None in this run.")
    else:
        for f in failures:
            if f["type"] == "answerable":
                lines.append(f"- Q{f['id']} (`{f['lang']}`): `{f['q']}` — expected `{f['expected_source']}`, got `{f['top_sources']}`")
            else:
                lines.append(f"- Q{f['id']} (`{f['lang']}`, unanswerable): `{f['q']}` — {f['note']}")

    lines.extend([
        "",
        "> Offline retrieval runs evaluate `expected_source` and `expected_fact` presence in top-4 retrieved chunks and use a BM25 score threshold (`< 3.5`) as a refusal proxy. Run `python -m eval.run_eval --live` with `SARVAM_API_KEY` set in `.env` to measure live Sarvam-105B grounding, refusal accuracy, and LLM latency.",
        "",
    ])
    RESULTS_FILE.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Call Sarvam-105B for answer grounding/refusal check.")
    parser.add_argument("--no-write", action="store_true", help="Do not overwrite eval/results.md.")
    args = parser.parse_args()
    run_eval(live=args.live, write_md=not args.no_write)
