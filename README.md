# JestersVault (prototype)

Scan trading cards with a phone or PC, identify the exact printing, review, then add to a
collection database on your PC. Magic: The Gathering first; built so other games plug in.

## First run on Windows (checklist)

The setup script's Windows paths were written but have **not yet been run on Windows**; the `--quick` step below
is the check. If anything fails, fix the project, not the machine, and note it here.

1. Install Python 3.11+ (3.13 is what was tested) and Git:
   `winget install Python.Python.3.13` and `winget install Git.Git`
   (or python.org's installer, ticking **Add python.exe to PATH**).
2. Open a **new** terminal (an old one won't see the change) and check `python --version` and `git --version`.
   If `python` opens the Microsoft Store, turn off the python.exe entries under Settings > Apps > Advanced app
   settings > App execution aliases, or use `py` instead of `python`.
3. Unzip the project somewhere ordinary, e.g. `Documents\CardVault` (not a hidden folder, no OneDrive-synced
   Desktop/Documents if it is set to "files on demand"; large downloads can stall there).
4. In that folder: `python scripts/bootstrap.py --quick` (about a minute: installs, loads two sets, builds the
   index, runs the tests). All 47 tests should pass.
5. Then the full 2015-forward data: `python scripts/bootstrap.py` (~20-30 min, ~7 GB, safe to re-run if interrupted).
6. Start it: `.venv\Scripts\python -m jestersvault.server`, open http://localhost:8000.
   The first start may show a Windows Firewall prompt: allow **Private networks** so your phone can reach it.
7. Phone: same Wi-Fi, open the Pair phone tab and scan the QR code.
8. `python scripts/doctor.py` should report "layout: OK". Run `python scripts/backup.py` before big changes.
9. Push to GitHub: create an empty private repo, then
   `git remote add origin <url>` and `git push -u origin main` (Git will open a one-time GitHub login).

Known things to watch on Windows: antivirus slowing the 60k image downloads (re-run bootstrap to resume), long paths
if the folder is nested deeply (keep it short), and the phone upload needing the firewall allowance in step 6.

## One working folder

Everything lives in a single folder (this one). Open your Claude Code session here and run everything from here.

```
CardVault/                   <- the one working folder (project root)
  jestersvault/  scripts/  tests/  README.md  CLAUDE.md  pyproject.toml  .git/   <- code
  .venv/                     <- the Python environment (created by bootstrap; nothing is installed system-wide)
  data/                      <- ALL program data; nothing is stored anywhere else
    jestersvault.db          <- database: card catalogue, YOUR COLLECTION, scans, corrections
    images/mtg/              <- reference card images (re-downloadable, large)
    index/                   <- recognition index (rebuildable)
    scans/                   <- every photo you uploaded + its cropped card (also future training data)
    test_photos/             <- drop YOUR labelled real photos here (set_number.jpg) for evaluate_real.py
    models/                  <- what the program learns from corrections (versioned)
    backups/                 <- zips made by scripts/backup.py
    token.txt                <- phone pairing token
```

* `python scripts/doctor.py` shows where everything is, how big it is, and warns if anything points outside the folder.
* `python scripts/backup.py` snapshots what cannot be re-created (database, scans, test photos, models, token), a few MB
  instead of GBs. Card images and the index are left out: the ingest scripts rebuild them. Run it before big changes.
* Moving to another computer or drive: copy the folder (or just `data/` + a fresh unzip of the code) and run `bootstrap.py`.
* The project was renamed from CardVault; an older working folder keeps its name, and `data/cardvault.db` is renamed to
  `jestersvault.db` automatically on first start.
* Put the folder somewhere ordinary (e.g. `Documents`), not inside a hidden directory.

## Run it

```bash
pip install -e ".[dev]"
python scripts/ingest_mtg.py --query "set:2xm" --query "set:m21"   # a few sets, for a quick start
python scripts/ingest_mtg.py --query "game:paper date>=2019-01-01"  # ~60k printings, ~6 GB of images, ~15 min
# or --bulk for everything. Any Scryfall search works, e.g. --query "set:mh3" to add one set.
python scripts/build_index.py
python -m jestersvault.server          # prints the desktop URL and the phone pairing link
python -m pytest                    # network-free tests
python scripts/evaluate.py --n 400  # accuracy on simulated phone photos
```

Desktop: open `http://localhost:8000`. Phone (same Wi-Fi): Pair tab -> scan the QR.

## How "mobile -> PC on my request" works

Phone uploads never touch the collection directly. Each photo becomes a **pending scan** in the
Inbox with ranked candidate printings. You review (from phone or PC) and commit; "Commit all
confident" bulk-accepts only scans the engine is sure about. If the PC is unreachable the phone
keeps photos in IndexedDB and uploads them when you tap Retry.

## Architecture (and why it scales to a product)

```
jestersvault/
  games/     one adapter + GameProfile per game (data source, art box, finishes, conditions)
  vision/    detect (card quad) -> features (embedding) -> index -> matcher (+ORB re-rank) -> finish
  db.py      portable SQL; every user table has owner_id; scans keep the photo + confirmed label
  server/    FastAPI + the single responsive web UI used by phone and desktop
scripts/     ingest, build_index, evaluate
```

- **Adding a game** = a new adapter in `games/` + register it. Vision, API, and UI are game-agnostic;
  finishes (`foil`, `etched`, `reverse_holo`, ...) are strings declared per game/printing.
- **Multi-user later**: `owner_id` is already on scans/collection; `server.app.auth()` is the one
  place to swap the pairing token for real accounts. SQLite -> Postgres is a connection-layer change.
- **Recognition is pluggable**: `Embedder` (classical v1) can be replaced by a trained CNN/ONNX model;
  the index stores the embedder version so stale indexes are refused. `CardIndex` is the seam for
  FAISS/pgvector once the catalogue spans many games.
- **Data flywheel**: every committed scan stores (photo, confirmed printing, confirmed finish). That is
  the labelled real-world data needed to train better recognition and a real foil classifier.

## How a scan is identified: an escalation ladder

Cheap checks run first and the ladder stops as soon as it is sure; it climbs to costlier checks only when
unsure, and only after every available check has run is a scan flagged for your attention. Each step is
recorded with its time and findings (`scans.result.checks`), because the learning step needs to know which
checks ran and which were wrong or silent.

| Step | What it does | Cost | Runs |
|---|---|---|---|
| detect | find the card, flatten it | ~10 ms | always |
| embedding | nearest cards by look | ~10 ms | always |
| geometry | keypoints that agree under one perspective transform | ~50 ms | always |
| ocr | read printed collector number, set code, title; cross-check each candidate; can *propose* a printing visual search missed | ~1 s | only if unsure |
| name | if the picture matched almost nothing, search the catalogue for the title that was read | ~1 s | only if unsure |
| symbol | set-symbol outline match | ~30 ms | diagnostics only (see below) |

To add a check: write a `_check_x(self, ctx)` method in `vision/matcher.py` and append it to `LADDER`.

Printed-text evidence is three-valued per field (matches / contradicts / not read). "Not read" is never a
contradiction (Alpha prints no number or set code). Safeguards found by measurement: a title that clearly
names another card vetoes a number claim (digit misreads); printed text naming a *different card than the
picture* needs geometric confirmation or becomes a "conflict" for human review; printings that share a printed
number (foil-only star twins, "The List" reprints) stay flagged as look-alikes, since text can never separate them.

## Measured accuracy (simulated phone photos, 150 photos, 2400 px, 40% from heavily-reprinted cards)

| | result |
|---|---|
| exact printing, visual only | 90.0% (hard cases 85.0%) |
| + printed text (OCR) | 90.7% (hard cases **88.3%**) |
| + set symbol | no change (see below) |
| "confident" flag | 56% of scans, precision **100%** |
| OCR read the collector number | 28% (85% on clean scans; 7% at 1280 px: the footer print is too small) |
| median time per scan | ~0.5 s (ladder stops early when sure) |

**Honest reading:** the second signal's value so far is *trustworthiness* (confident precision 95% -> 100% after
fixing the way text evidence was trusted) more than raw accuracy (+0.7 pts overall, +3 on hard cases).
Real phone photos are usually sharper relative to the card than my simulation, so OCR should read more of
them; that is exactly what `evaluate_real.py` will tell us.

**Also measured and rejected:** verifying 40 look-alikes instead of 12 when unsure (131 of 150 simulated photos
right both with and without it, 0.6 s slower).

**Measured and rejected:** the set-symbol check is a real signal alone (70% vs 38% chance at picking the right
printing among same-card printings) but added nothing when fused (500 photos: 88.2% with or without it, worse
at higher weights, also when applied only as a same-card tie-break). Its weight is therefore 0
(`SYMBOL_WEIGHT` in `matcher.py`); it still runs in `Matcher(diagnostics=True)` so real photos can show whether
that changes. A check does not get to influence answers until measurement says it earns it.

**Capture advice that follows from the data:** upload the full-resolution photo (don't shrink it), fill the
frame with the card, keep it sharp and glare-free. The app records blur and glare *relative to the matched scan*
(white text boxes are not glare; flat art is not blur) and says "retake may help" when a photo is the problem.

## Scale check (61,157 printings: every paper printing since 2019)

Simulated photos, visual checks only, 300 photos: right card 94.3% (vs ~96% at 2k cards), exact printing 86.7%
(vs ~88-90%), "confident" fires on 39% of scans (was ~50-56%) and stays 100% precise, ~0.5 s per scan
(embedding search ~120 ms). Index: 1.5 GB in memory, ~4 min to build, ~10 s to load at server start. A bigger
catalogue means more look-alikes, which shows up as fewer confident scans, not wrong confident ones.
The index is brute-force today; FAISS/pgvector is the planned swap if it grows past a few hundred thousand cards.

## Test it on your real photos (the number that matters)

```bash
python scripts/evaluate_real.py                         # reads data/test_photos/ (files named  set_number[_finish].jpg)
python scripts/evaluate_real.py --dir ~/card_photos     # or any other folder; or a labels.csv next to the photos
python scripts/evaluate_real.py --from-db               # photos you already scanned and committed
```

Name files like `m21_130.jpg`, `2xm_001_foil.jpg`, `lea_161.jpg` (or give `file,set,number,finish` in `labels.csv`).
50-100 cards is plenty: mix eras, include cards with many reprints, include foils *and* non-foils of the same
card, photograph the way you really scan (sleeves, glare, ordinary light). It reports each check's value
separately, ranks failures with the full check trail and photo-quality problems, and says which sets
it skipped because they aren't ingested. `--from-db` labels are biased toward the app's own guesses; a labelled
folder is the unbiased test.

### First real photos (11 cards, 2026-12-12, one phone, mostly one set)

Before fixes: 9 of 11 exact printings (one more had been accepted wrongly by hand, then corrected); the collector
number was never read, because modern frames print `R 0145` and only `0145 R` was understood. After fixing that,
the card outline under glare, and adding the title search: 11 of 11. The same photos were used to find the
problems, so this is **not** an independent accuracy figure.

## Learning from corrections (local only; nothing leaves the machine)

Built so far: every commit is compared with what the app predicted and stored in `corrections`
(`confirmed | wrong_card | wrong_printing | wrong_finish`, plus whether the app had claimed to be confident),
next to the photo, the full check trail and the quality measurements. Confirmations are kept too, because they
measure how often each check is right.

Planned (step 3), per the design agreed: diagnose each correction with evidence (which checks were wrong or
silent, where two printings truly differ pixel-wise, per-region foil measurements using each game's
`FinishSpec.foil_regions`), remember narrow confusable-pair knowledge immediately, and only promote learned
rules/models after they beat the old ones on held-out and regression data. It never edits its own code.

Per-game differences (finish names, where foil appears, how numbers/set codes are printed) are data in each
`GameProfile` (`finish_specs`, `text_parser`, `title_box`/`footer_box`/`symbol_band`), not engine code.

## Known limitations / next steps

1. **Foil/finish is the weakest part.** Magic prints a star between set code and language on foils and a dot on
   non-foils; `vision/mark.py` reads it when it can (confidence 0.75, so you still confirm). On the first real
   photos it read 10 of 10 outlined cards correctly, but only one of those was a foil. Otherwise: a chroma-drift heuristic, calibrated on *simulated* foil only,
   and the UI always asks you to confirm when both finishes exist. Next: multi-frame capture + a classifier
   trained on real confirmed scans. Holo / reverse-holo / textured foils need per-game handling.
2. **Same art, same printed number** (7ED vs its foil-only ★ twin, "The List" reprints) can be separated by neither
   image nor text; the engine flags these as look-alikes instead of guessing.
3. Card detection is good enough for matching (~96% right card) but quad corners are loose (~69% within 3% of
   truth on simulated photos); refine before adding OCR of collector numbers.
4. Double-faced cards index the front face only. Non-English cards are not yet handled.
5. Phone browsers only allow live camera over HTTPS; the prototype uses the native camera via file input
   (works over plain HTTP). A native app (React Native/Flutter) with an on-device model is the long-term mobile client.
6. Prices come from Scryfall's embedded TCGplayer/Cardmarket/eBay-derived fields; check Scryfall's terms
   and each price source's licensing before commercialising.
