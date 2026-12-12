# JestersVault: project context for Claude Code

Trading-card scanner + collection manager. Phone/PC photo -> identify exact printing -> review inbox -> collection DB on the PC.
Magic: The Gathering first (proof of concept); designed to cover every TCG eventually and possibly be commercialised.
See README.md for architecture, measured accuracy and commands. Run `python scripts/bootstrap.py` on a new machine; tests: `python -m pytest -q`.

## Owner's requirements (do not drop these)
- Desktop + mobile; phone uploads go to an INBOX and only enter the collection when the user commits them.
- Expandable to all TCGs: per-game differences (finish names, where foil appears, how numbers/set codes are printed,
  text regions) are DATA in `jestersvault/games/*` GameProfile / FinishSpec / text parsers, never hard-coded in the engine.
- Redundancy: before a scan is flagged "needs attention" the app must have run every check it has (escalation ladder in
  `vision/matcher.py`, cheapest first, stop when sure). A new check = one `_check_x` method appended to LADDER.
- LEARNING FROM CORRECTIONS, entirely local, nothing sent outside. When a user corrects a card, the program should work
  out WHY it was wrong and adapt so it isn't repeated (e.g. Pokemon holo vs reverse holo differ in WHERE the foil is on
  the card face). Design agreed: diagnose with evidence -> remember narrow confusable-pair knowledge immediately ->
  promote learned rules/models only after they beat the old ones on held-out + regression data (versioned, rollbackable).
  It never edits its own source code. A single correction is a hypothesis, not a rule.

## Agreed roadmap (in order)
1. DONE  OCR (printed number/set/title) wired in as an independent second signal via the ladder.
2. DONE  Real-photo harness (`scripts/evaluate_real.py`) + `corrections` table recording predicted vs confirmed.
         NEXT ACTION: run the harness on the owner's REAL photos (files named set_number[_finish].jpg). All results so
         far are on SIMULATED photos and are optimistic proxies.
   (2026-12-12: first 11 real photos run; fixes from them are in README "First real photos". Need more, and foils.)
3. TODO  Diagnosis of corrections: error type (wrong card / printing / finish / bad photo), per-region foil sheen using
         FinishSpec.foil_regions, pixel-diff maps between confusable printings, confusable-pair memory, finish classifier
         trained on confirmed labels (replaces the heuristic in vision/finish.py), promotion gates.
4. TODO  Pokemon adapter (holo / reverse holo / non-holo) to prove the design generalises beyond Magic.
Catalogue scope for testing: Magic printings from 2015 onward (`game:paper date>=2015-01-01`).

## Hard-won lessons (measured, don't re-learn them)
- Evaluate every check's marginal value; don't add weight on intuition. The set-symbol check beats chance alone (70% vs 38%)
  but added NOTHING when fused (500 photos), so SYMBOL_WEIGHT = 0; it runs only with Matcher(diagnostics=True).
- Printed text must never be trusted blindly: a title that clearly names another card vetoes a number claim (digit
  misreads); text naming a different card than the picture needs geometric confirmation else verdict "conflict";
  printings sharing a printed number (foil-only star twins, "The List" reprints) stay flagged as look-alikes.
  "Not read" is never a contradiction (Alpha has no number/set code).
- The detector once returned the whole frame as "the card" and a "found" metric hid it: always score detection against
  ground truth. Quality (blur/glare) is measured RELATIVE to the matched reference scan, not with absolute thresholds.
- OCR: try the plain read first, retry with contrast+sharpening only if no collector number was read.
- Index is brute-force cosine (61k cards: 1.5 GB RAM, ~0.5 s/scan). FAISS/pgvector is the planned swap if it grows a lot.
- Finish (foil vs non-foil) is the weakest area; the heuristic is calibrated on SIMULATED foil only.

## One working folder (owner's rule)
The project root is the single working folder; it contains the code, `.venv/`, and `data/` with EVERY database, image, photo,
model and backup (see README "One working folder"). Never store program data elsewhere; use the paths in `jestersvault/config.py`
(add a new constant + create it in `ensure_dirs()` for any new kind of data). Tests must clean up after themselves.
`scripts/doctor.py` verifies the layout; `scripts/backup.py` backs up the irreplaceable parts (the collection DB, scans, models).
The project was renamed CardVault -> JestersVault; the folder on disk keeps its old name, so do not rename it.

## Environment status
Owner's computer is "Armageddon" (Windows, assumed). Python/Git being installed; follow README "First run on Windows".
The bootstrap script's Windows paths are UNTESTED: if `python scripts/bootstrap.py --quick` fails there, fix the project
and add a regression test where possible. Cloud sessions cannot reach that computer (Remote Control folders were
listed as not available), so development happens in a Claude Code session running on it.

## Conventions
- Plain portable SQL (SQLite now, Postgres later); owner_id on user tables; scans keep photo + check trail + final label.
- Add a regression test for every bug found. Keep tests network-free (tests/conftest.py builds a fake catalogue).
- Keep `data/` out of git (card images are large and regenerated by the ingest scripts).
- Pin opencv-python-headless 4.x (5.x dropped HOGDescriptor).
