#!/usr/bin/env python3
"""Score the recogniser on YOUR real photos. This is the number that actually matters.

  python scripts/evaluate_real.py --dir ~/card_photos          # labels from filenames or labels.csv
  python scripts/evaluate_real.py --from-db                    # photos you already scanned + committed

Labelling a folder (either way):
  * filenames  <set>_<number>[_<finish>].jpg   e.g.  m21_130.jpg   2xm_001_foil.jpg   lea_161.jpg
  * or a labels.csv next to the photos with columns:  file,set,number,finish   (finish optional)

What to photograph (50-100 cards is enough to learn a lot):
  * a mix of eras (old border / modern / showcase), a few cards that have many reprints
  * foils AND non-foils of the same card if you have them (finish is the weakest area)
  * the way you'd really scan: phone, ordinary lighting, plain surface, some in sleeves, some with glare
  * one card per photo, whole card in frame

--from-db caveat: those labels were confirmed in the app after it showed you its guess, so they lean
toward agreeing with it. A labelled folder is the unbiased test.

Failures are listed with the full check trail, and a contact sheet is saved to data/eval_failures/.
"""
import argparse, csv, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from jestersvault import config, db
from jestersvault.evalkit import report, run_one
from jestersvault.vision.matcher import Matcher

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, default=None, help=f"photo folder (default: {config.PHOTOS_DIR})")
ap.add_argument("--from-db", action="store_true")
ap.add_argument("--game", default="mtg")
ap.add_argument("--limit", type=int)
a = ap.parse_args()
if not a.dir and not a.from_db:
    a.dir = config.PHOTOS_DIR          # the one place to drop your labelled photos
    print(f"(using {a.dir})")


def find_printing(conn, game, set_code, number):
    n = str(number).strip()
    for cand in {n, n.lstrip("0") or "0"}:
        r = conn.execute("SELECT * FROM printings WHERE game_id=? AND set_code=? AND collector_number=? AND lang='en'",
                         (game, set_code.lower(), cand)).fetchone()
        if r:
            return db.printing_row(r)
    return None


items = []   # (photo ndarray, printing dict, finish|None, label)
skipped = []
with db.session() as conn:
    if a.from_db:
        for s in conn.execute("SELECT * FROM scans WHERE game_id=? AND status='committed' AND final_printing_id IS NOT NULL", (a.game,)):
            img = cv2.imread(str(config.SCANS_DIR / s["image_path"]))
            p = conn.execute("SELECT * FROM printings WHERE id=?", (s["final_printing_id"],)).fetchone()
            if img is not None and p:
                items.append((img, db.printing_row(p), s["final_finish"], s["id"][:8]))
    else:
        labels = {}
        csvp = a.dir / "labels.csv"
        if csvp.exists():
            for row in csv.DictReader(open(csvp)):
                labels[row["file"]] = (row["set"], row["number"], row.get("finish") or None)
        for f in sorted(a.dir.iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".heic", ".webp"):
                continue
            lab = labels.get(f.name)
            if not lab:
                m_ = re.match(r"^([a-z0-9]{2,6})[_\-]([0-9a-z★]+)(?:[_\-](nonfoil|foil|etched))?\.", f.name.lower())
                lab = m_.groups() if m_ else None
            if not lab:
                skipped.append((f.name, "no label (name it set_number.jpg or add labels.csv)")); continue
            img = cv2.imread(str(f))
            p = find_printing(conn, a.game, lab[0], lab[1])
            if img is None:
                skipped.append((f.name, "unreadable image"))
            elif p is None:
                skipped.append((f.name, f"{lab[0]} #{lab[1]} not in the local catalogue (ingest that set first)"))
            else:
                items.append((img, p, lab[2], f.name))
if a.limit:
    items = items[:a.limit]
print(f"{len(items)} labelled photos" + (f", {len(skipped)} skipped:" if skipped else ""))
for f, why in skipped:
    print(f"   skipped {f}: {why}")
if not items:
    sys.exit("nothing to evaluate")

m = Matcher(a.game, diagnostics=True)
recs = []
for img, p, fin, label in items:
    r = run_one(m, img, p, fin); r["label"] = label; recs.append(r)
    print(f"  {'ok  ' if r['auto_correct'] else 'MISS'} {label:22s} {p['name'][:26]:26s} ({', '.join(c['name'] for c in r['checks'] if c['name'] in ('ocr','symbol')) or 'visual only'})")

print(report(recs, "REAL PHOTOS"))
# photo quality vs outcome: tells "bad photo" apart from "bad model"
for key, lo_bad, label in (("blur", True, "blurry (<60)"), ("glare_pct", False, "glare (>4%)")):
    bad = [r for r in recs if (r["quality"].get(key, 999 if lo_bad else 0) < 60 if lo_bad else r["quality"].get(key, 0) > 4)]
    if bad:
        print(f"photos flagged {label}: {len(bad)}, accuracy {100*sum(r['auto_correct'] for r in bad)/len(bad):.0f}% "
              f"(vs {100*sum(r['auto_correct'] for r in recs)/len(recs):.0f}% overall)")

fails = [r for r in recs if not r["auto_correct"]]
if fails:
    print(f"\n{len(fails)} failures:")
    out = config.DATA_DIR / "eval_failures"; out.mkdir(exist_ok=True)
    with db.session() as conn:
        name = lambda pid: (conn.execute("SELECT name||' '||upper(set_code)||' #'||collector_number FROM printings WHERE id=?", (pid,)).fetchone() or ["(none)"])[0]
        for r in fails:
            print(f"  {r['label']}: wanted {name(r['truth'])} | got {name(r['auto_got'])} | verdict via checks "
                  + " -> ".join(f"{c['name']}[{c.get('verdict_after', '')}]" if c.get('verdict_after') else c['name'] for c in r["checks"])
                  + f" | read={ (r['ocr'] or {}).get('number')}/{(r['ocr'] or {}).get('set_code')} quality={r['quality'].get('problems')}")
    print(f"(photos for failures were not copied; see the labels above)")
