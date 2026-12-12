#!/usr/bin/env python3
"""Measure what each check in the ladder is worth, on simulated phone photos.

  python scripts/evaluate.py --n 150 --size 2400      # OCR needs a phone-sized photo to read small print
  python scripts/evaluate.py --n 300 --size 1280      # low-res: OCR can't help; shows the visual-only floor

Every photo is run with escalate='all' so each check's contribution can be isolated, then the
automatic ladder (stops when sure) is run too, to see how often and how far it climbs.
"""
import argparse, collections, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from jestersvault import config, db
from jestersvault.vision.detect import CANON_H, CANON_W
from jestersvault.vision.matcher import Matcher
from jestersvault.vision.synth import simulate_photo

ap = argparse.ArgumentParser()
ap.add_argument("--game", default="mtg")
ap.add_argument("--n", type=int, default=150)
ap.add_argument("--size", type=int, default=2400, help="photo height in px (width = 0.75 x)")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--hard-frac", type=float, default=0.4)
a = ap.parse_args()

rng = np.random.default_rng(a.seed); random.seed(a.seed)
with db.session() as c:
    rows = [dict(r) for r in c.execute("SELECT id, card_key, name, finishes, image_path FROM printings WHERE game_id=? AND image_path IS NOT NULL", (a.game,))]
by_key = collections.Counter(r["card_key"] for r in rows)
hard = [r for r in rows if by_key[r["card_key"]] >= 10]
easy = [r for r in rows if by_key[r["card_key"]] < 10]
k = int(a.n * a.hard_frac)
sample = random.sample(hard, min(k, len(hard))) + random.sample(easy, min(a.n - k, len(easy)))

m = Matcher(a.game, diagnostics=True)
print(f"OCR available: {m.ocr_enabled}   ladder: {[n for n, _ in m.LADDER]}")
S = collections.Counter(); T = collections.defaultdict(list)
for r in sample:
    ref = cv2.imread(str(config.IMAGES_DIR / r["image_path"]))
    ref = cv2.resize(ref, (CANON_W * 2, CANON_H * 2), interpolation=cv2.INTER_AREA)  # simulate from a sharper source
    photo = simulate_photo(ref, rng, out_size=(a.size, int(a.size * 0.75)))
    is_hard = by_key[r["card_key"]] >= 10
    seg = "hard" if is_hard else "easy"

    res = m.identify(photo, topk=0, escalate="all")
    S["n"] += 1; S[f"{seg}_n"] += 1
    cs = res.candidates
    truth = r["id"]
    visual = res.visual_top
    nosym = max(cs, key=lambda c: c["score"] - c["sym_bonus"])["id"]
    full = cs[0]["id"]
    for label, got in (("visual", visual), ("visual+ocr", nosym), ("visual+ocr+symbol", full)):
        S[f"{label}"] += got == truth; S[f"{label}_{seg}"] += got == truth
    S["in_shortlist"] += any(c["id"] == truth for c in cs)
    # OCR in isolation
    rd = res.ocr or {}
    S["ocr_read_number"] += rd.get("number") is not None
    S["ocr_read_set"] += bool(rd.get("set_code"))
    strong = [c for c in cs if (c.get("evidence") or {}).get("level") == "strong"]
    if strong:
        S["ocr_exact_claims"] += 1
        S["ocr_exact_correct"] += strong[0]["id"] == truth
    # symbol in isolation: among printings of the same card, does the best symbol score pick the truth?
    same = [c for c in cs if c["card_key"] == r["card_key"] and c.get("symbol") is not None]
    if len(same) >= 2 and any(c["id"] == truth for c in same):
        S["sym_trials"] += 1
        S["sym_picks_truth"] += max(same, key=lambda c: c["symbol"])["id"] == truth
        S["sym_chance"] += 1 / len(same)
    S[f"verdict_{res.verdict}"] += 1
    if res.confident:
        S["confident"] += 1; S["confident_correct"] += full == truth
    T["all_ms"].append(sum(c["ms"] for c in res.checks))

    auto = m.identify(photo, topk=0, escalate="auto")
    ran = [c["name"] for c in auto.checks if c["name"] in ("ocr", "symbol")]
    S["auto_stop_" + ("visual" if not ran else "+".join(ran))] += 1
    S["auto_confident"] += auto.confident; S["auto_confident_correct"] += auto.confident and auto.candidates[0]["id"] == truth
    S["auto_correct"] += auto.candidates[0]["id"] == truth
    T["auto_ms"].append(sum(c["ms"] for c in auto.checks))

n = S["n"]; pct = lambda x, d=n: f"{100 * x / max(d, 1):5.1f}%"
print(f"\n== {n} simulated photos, {a.size}px tall ==")
print("exact-printing top-1 accuracy, adding one check at a time (all checks forced on):")
for label in ("visual", "visual+ocr", "visual+ocr+symbol"):
    print(f"  {label:20s} {pct(S[label])}   easy {pct(S[label + '_easy'], S['easy_n'])}  hard {pct(S[label + '_hard'], S['hard_n'])}")
print(f"truth within visual shortlist : {pct(S['in_shortlist'])}")
print(f"OCR read number {pct(S['ocr_read_number'])}   set code {pct(S['ocr_read_set'])}   "
      f"| claimed an exact printing {pct(S['ocr_exact_claims'])}, of which correct {pct(S['ocr_exact_correct'], S['ocr_exact_claims'])}")
if S["sym_trials"]:
    print(f"symbol alone among same-card printings: picks truth {pct(S['sym_picks_truth'], S['sym_trials'])}  vs chance {pct(S['sym_chance'], S['sym_trials'])}  (n={S['sym_trials']})")
print("verdicts (all checks):", {k[8:]: v for k, v in S.items() if k.startswith("verdict_")})
print(f"'confident' (all checks): {pct(S['confident'])} of scans, precision {pct(S['confident_correct'], S['confident'])}")
print("\nautomatic ladder (stops when sure):")
print(f"  accuracy {pct(S['auto_correct'])}   confident {pct(S['auto_confident'])} -> precision {pct(S['auto_confident_correct'], S['auto_confident'])}")
print("  stopped after:", {k[10:]: f"{pct(v)}" for k, v in S.items() if k.startswith("auto_stop_")})
print(f"  latency: median {np.median(T['auto_ms']):.0f} ms (auto)  vs  {np.median(T['all_ms']):.0f} ms (all checks)")
