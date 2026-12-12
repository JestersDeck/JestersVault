"""Scoring shared by the simulated-photo and real-photo evaluations, so both are judged by
exactly the same rules."""
import collections

import numpy as np


def run_one(m, photo, truth: dict, truth_finish: str | None = None) -> dict:
    """truth: printing row dict (id, card_key, ...). Runs every check, then the automatic ladder."""
    res = m.identify(photo, topk=0, escalate="all")
    auto = m.identify(photo, topk=0, escalate="auto")
    cs = res.candidates
    strong = [c for c in cs if (c.get("evidence") or {}).get("level") == "strong"]
    same = [c for c in cs if c["card_key"] == truth["card_key"] and c.get("symbol") is not None]
    rec = {
        "truth": truth["id"], "name": truth["name"],
        "visual": res.visual_top == truth["id"],
        "visual_ocr": bool(cs) and max(cs, key=lambda c: c["score"] - c["sym_bonus"])["id"] == truth["id"],
        "visual_ocr_symbol": bool(cs) and cs[0]["id"] == truth["id"],
        "in_shortlist": any(c["id"] == truth["id"] for c in cs),
        "ocr_number": (res.ocr or {}).get("number") is not None,
        "ocr_set": bool((res.ocr or {}).get("set_code")),
        "ocr_claim": bool(strong), "ocr_claim_correct": bool(strong) and strong[0]["id"] == truth["id"],
        "sym_trial": len(same) >= 2 and any(c["id"] == truth["id"] for c in same),
        "sym_correct": len(same) >= 2 and max(same, key=lambda c: c["symbol"])["id"] == truth["id"],
        "sym_chance": 1 / len(same) if same else 0.0,
        "verdict": res.verdict, "confident": res.confident,
        "all_correct": bool(cs) and cs[0]["id"] == truth["id"],
        "auto_correct": bool(auto.candidates) and auto.candidates[0]["id"] == truth["id"],
        "auto_confident": auto.confident,
        "auto_ran": "+".join(c["name"] for c in auto.checks if c["name"] in ("ocr", "symbol")) or "visual only",
        "auto_ms": sum(c["ms"] for c in auto.checks), "all_ms": sum(c["ms"] for c in res.checks),
        "quality": res.quality or {},
        "got": cs[0]["id"] if cs else None, "auto_got": auto.candidates[0]["id"] if auto.candidates else None,
        "checks": auto.checks, "ocr": res.ocr,
    }
    if truth_finish is not None and auto.finish:
        rec["finish_correct"] = auto.finish.finish == truth_finish
        rec["finish_guessed"] = auto.finish.finish
    return rec


def _p(x, d):
    return f"{100 * x / d:5.1f}%" if d else "  n/a "


def report(recs: list[dict], title: str, segment=None) -> str:
    n = len(recs)
    out = [f"\n== {title}: {n} photos =="]
    out.append("exact-printing top-1, adding one check at a time (all checks forced on):")
    for key, label in (("visual", "visual"), ("visual_ocr", "visual+ocr"), ("visual_ocr_symbol", "visual+ocr+symbol")):
        line = f"  {label:20s} {_p(sum(r[key] for r in recs), n)}"
        if segment:
            for seg in sorted({segment(r) for r in recs}):
                sub = [r for r in recs if segment(r) == seg]
                line += f"   {seg} {_p(sum(r[key] for r in sub), len(sub))}"
        out.append(line)
    out.append(f"truth within visual shortlist : {_p(sum(r['in_shortlist'] for r in recs), n)}")
    claims = [r for r in recs if r["ocr_claim"]]
    out.append(f"OCR read number {_p(sum(r['ocr_number'] for r in recs), n)}   set code {_p(sum(r['ocr_set'] for r in recs), n)}"
               f"   | claimed an exact printing {_p(len(claims), n)}, of which correct {_p(sum(r['ocr_claim_correct'] for r in claims), len(claims))}")
    tr = [r for r in recs if r["sym_trial"]]
    if tr:
        out.append(f"symbol alone among same-card printings: picks truth {_p(sum(r['sym_correct'] for r in tr), len(tr))}"
                   f"  vs chance {_p(sum(r['sym_chance'] for r in tr), len(tr))}  (n={len(tr)})")
    out.append("verdicts: " + str(dict(collections.Counter(r["verdict"] for r in recs))))
    conf = [r for r in recs if r["confident"]]
    out.append(f"'confident' (all checks): {_p(len(conf), n)} of scans, precision {_p(sum(r['all_correct'] for r in conf), len(conf))}")
    ac = [r for r in recs if r["auto_confident"]]
    out.append("\nautomatic ladder (stops when sure):")
    out.append(f"  accuracy {_p(sum(r['auto_correct'] for r in recs), n)}   confident {_p(len(ac), n)} -> precision {_p(sum(r['auto_correct'] for r in ac), len(ac))}")
    out.append("  stopped after: " + str({k: _p(v, n) for k, v in collections.Counter(r['auto_ran'] for r in recs).items()}))
    out.append(f"  latency: median {np.median([r['auto_ms'] for r in recs]):.0f} ms (auto) vs {np.median([r['all_ms'] for r in recs]):.0f} ms (all checks)")
    fin = [r for r in recs if "finish_correct" in r]
    if fin:
        out.append(f"finish (foil vs non-foil) correct: {_p(sum(r['finish_correct'] for r in fin), len(fin))} (n={len(fin)})")
    return "\n".join(out)
