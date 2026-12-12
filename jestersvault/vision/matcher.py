"""Photo -> ranked candidate printings (+ finish guess), by an escalation ladder of checks.

Cheap checks run first and the ladder stops as soon as the answer is sure. If it is not sure,
it climbs to the next, costlier check. Only after every available check has run does a scan
get flagged "needs your attention". Each step is recorded in `checks` (name, time, what it
found) so that when a user later corrects a scan, the learning step can see exactly which
checks were run and which of them were wrong or silent.

The ladder:
  detect -> embedding -> geometry (ORB keypoints)         always (~50 ms)
         -> ocr (printed number / set code / title)       only if still unsure (~1 s)
         -> name (search the catalogue by the title)      only if the picture match is weak
         -> symbol (set-symbol outline)                   diagnostics only: measured as no help so far
To add a check: write a method `_check_x(self, ctx) -> str` and append it to LADDER.
"""
import difflib
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import config, db
from ..games import get_profile
from . import ocr as ocr_mod
from .detect import CANON_H, CANON_W, HIRES_H, HIRES_W, Detection, find_card, warp_quad
from .evidence import evaluate as ocr_evidence, norm, _leading_int
from .features import Embedder
from .finish import FinishGuess, estimate_finish
from .index import CardIndex
from .mark import MARK_H, MARK_W, read_mark
from .quality import measure as measure_quality, problems as quality_problems
from .symbol import symbol_score

# How much the set-symbol check moves the ranking. MEASURED to add nothing on simulated photos (500 photos:
# 88.2% with or without it, and worse at higher weights), so it is 0: the check can still be run and
# recorded for diagnosis (Matcher(diagnostics=True)), but it does not influence answers. Re-measure on real
# photos (scripts/evaluate_real.py) and raise this only if the data shows a gain.
SYMBOL_WEIGHT = 0.0
SHORTLIST = 12
INLIER_FULL_SCORE = 60.0   # RANSAC inliers that count as a "certain" geometric match
WEAK_INLIERS = 20          # below this the picture has not really matched anything
NAME_CUTOFF = 0.75         # how close a read title must be to a catalogue name to propose it
MARK_CONFIDENCE = 0.75     # printed finish mark; under the 0.8 bulk-commit bar until more real foils confirm it


@dataclass
class MatchResult:
    detection: Detection
    card: np.ndarray                 # canonical, upright crop shown to the user
    candidates: list[dict] = field(default_factory=list)
    finish: FinishGuess | None = None
    confident: bool = False
    ambiguous_printing: bool = False
    visual_top: str | None = None
    verdict: str = "visual_only"     # agree | ocr_rescue | conflict | card_confirmed | visual_only | no_match
    checks: list[dict] = field(default_factory=list)
    ocr: dict | None = None
    quality: dict | None = None

    def to_dict(self) -> dict:
        return {
            "detected": self.detection.found,
            "candidates": self.candidates,
            "finish": self.finish.to_dict() if self.finish else None,
            "confident": self.confident,
            "ambiguous_printing": self.ambiguous_printing,
            "verdict": self.verdict,
            "checks": self.checks,
            "ocr": self.ocr,
            "quality": self.quality,
            "timings_ms": {c["name"]: c["ms"] for c in self.checks},
        }


@dataclass
class _Ctx:
    """Everything the checks share for one identification."""
    img: np.ndarray
    det: Detection
    views: list[np.ndarray]                       # canonical card: as detected, and flipped 180
    qvecs: list[np.ndarray] = field(default_factory=list)
    cands: dict[str, dict] = field(default_factory=dict)
    hires: list[np.ndarray] | None = None          # 488x680 card (both orientations), made on demand
    ocr: ocr_mod.OcrReading | None = None
    visual_top: str | None = None                  # best printing by visual evidence alone


class _RefCache:
    """Small LRU of reference images (canonical + full size) and their ORB descriptors."""

    def __init__(self, orb, cap: int = 1024):
        self.orb, self.cap, self.d, self.full = orb, cap, OrderedDict(), OrderedDict()

    def get(self, image_path: str):
        if image_path in self.d:
            self.d.move_to_end(image_path)
            return self.d[image_path]
        img = cv2.imread(str(config.IMAGES_DIR / image_path))
        if img is None:
            return None
        img = cv2.resize(img, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        self.d[image_path] = (img, kp, des)
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
        return self.d[image_path]

    def get_full(self, image_path: str):
        if image_path not in self.full:
            img = cv2.imread(str(config.IMAGES_DIR / image_path))
            if img is None:
                return None
            self.full[image_path] = cv2.resize(img, (HIRES_W, HIRES_H), interpolation=cv2.INTER_AREA)
            if len(self.full) > 64:
                self.full.popitem(last=False)
        return self.full[image_path]


class Matcher:
    def __init__(self, game_id: str, index: CardIndex | None = None, use_ocr: bool = True, diagnostics: bool = False):
        self.game_id = game_id
        self.profile = get_profile(game_id)
        self.embedder = Embedder(self.profile.art_box)
        self.index = index or CardIndex.load(game_id)
        if self.index is None:
            raise RuntimeError(f"No index for {game_id!r}. Run: python scripts/build_index.py --game {game_id}")
        if self.index.version != self.embedder.version:
            raise RuntimeError(f"Index built with {self.index.version}, code is {self.embedder.version}: rebuild it.")
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.refs = _RefCache(self.orb)
        self.ocr_enabled = use_ocr and ocr_mod.available() and bool(self.profile.footer_box)
        with db.session() as c:
            self.known_sets = {r[0] for r in c.execute(
                "SELECT DISTINCT set_code FROM printings WHERE game_id=? AND set_code IS NOT NULL", (game_id,))}
        # The ladder, cheapest first. (name, method). Append here to add a check.
        self.LADDER = [("ocr", self._check_ocr), ("name", self._check_name)] if self.ocr_enabled else []
        self._names: dict[str, set[str]] | None = None
        if self.profile.symbol_band and (SYMBOL_WEIGHT > 0 or diagnostics):
            self.LADDER.append(("symbol", self._check_symbol))

    # ---------------------------------------------------------------- helpers
    def _inliers(self, kp_a, des_a, kp_b, des_b) -> int:
        if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
            return 0
        pairs = self.bf.knnMatch(des_a, des_b, k=2)
        good = [m for p in pairs if len(p) == 2 for m, n in [p] if m.distance < 0.8 * n.distance]
        if len(good) < 8:
            return len(good) // 2
        src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        return int(mask.sum()) if mask is not None else 0

    def _verify(self, ctx: _Ctx, cand: dict, views: tuple[int, ...]) -> int:
        ref = self.refs.get(cand["image_path"]) if cand.get("image_path") else None
        if not ref:
            return 0
        best = 0
        for v in views:
            key = ("orb", v)
            if key not in ctx.__dict__:
                ctx.__dict__[key] = self.orb.detectAndCompute(cv2.cvtColor(ctx.views[v], cv2.COLOR_BGR2GRAY), None)
            kp, des = ctx.__dict__[key]
            best = max(best, self._inliers(kp, des, ref[1], ref[2]))
        return best

    def _hires(self, ctx: _Ctx) -> list[np.ndarray]:
        if ctx.hires is None:
            if ctx.det.found:
                h = warp_quad(ctx.img, ctx.det.quad)
            else:
                h = cv2.resize(ctx.img, (HIRES_W, HIRES_H), interpolation=cv2.INTER_AREA)
            ctx.hires = [h, cv2.rotate(h, cv2.ROTATE_180)]
        return ctx.hires

    def _add(self, ctx: _Ctx, rows: list[dict], views: tuple[int, ...] | None = None) -> None:
        """Bring printings into the running: score them by look, then verify by geometry."""
        new = [p for p in rows if p["id"] not in ctx.cands]
        scored = self.index.score_ids(ctx.qvecs, [p["id"] for p in new])
        for p in new:
            emb, q = scored.get(p["id"], (0.0, 0))
            c = ctx.cands[p["id"]] = {**p, "emb_score": emb, "_view": q, "inliers": 0, "injected": True}
            c["inliers"] = self._verify(ctx, c, views or (q,))
            if ctx.ocr:
                c["evidence"] = ocr_evidence(ctx.ocr, c)

    def _rows(self, ids: list[str]) -> list[dict]:
        with db.session() as c:
            return [db.printing_row(r) for r in c.execute(
                f"SELECT * FROM printings WHERE id IN ({','.join('?' * len(ids))})", ids)]

    # ---------------------------------------------------------------- checks (each returns a note)
    def _check_name(self, ctx: _Ctx) -> str:
        """A readable title names the card even when the picture cannot (card cut off, edges not found)."""
        title = norm(ctx.ocr.title if ctx.ocr else None)
        if len(title) < 5 or max(c["inliers"] for c in ctx.cands.values()) >= WEAK_INLIERS:
            return "not needed"
        if self._names is None:
            self._names = {}
            with db.session() as c:
                for (name,) in c.execute("SELECT DISTINCT name FROM printings WHERE game_id=?", (self.game_id,)):
                    for face in [name, *name.split("//")]:
                        self._names.setdefault(norm(face), set()).add(name)
        close = difflib.get_close_matches(title, list(self._names), n=3, cutoff=NAME_CUTOFF)
        names = sorted({n for k in close for n in self._names[k]})
        if not names:
            return "title matches no card name"
        with db.session() as c:
            ids = [r[0] for r in c.execute(f"SELECT id FROM printings WHERE game_id=? AND name IN "
                                           f"({','.join('?' * len(names))})", (self.game_id, *names))]
        best = sorted(self.index.score_ids(ctx.qvecs, ids).items(), key=lambda kv: -kv[1][0])[:8]
        self._add(ctx, self._rows([i for i, _ in best]), views=(0, 1))
        return f"title suggests {', '.join(names[:2])}"

    def _check_ocr(self, ctx: _Ctx) -> str:
        top = ctx.cands[ctx.visual_top]
        first = top["_view"]
        hires = self._hires(ctx)
        rd = ocr_mod.read_card(hires[first], self.profile, self.known_sets)
        if not rd.any:                       # nothing legible: maybe our orientation guess was wrong
            rd = ocr_mod.read_card(hires[1 - first], self.profile, self.known_sets)
            if rd.any:
                for c in ctx.cands.values():
                    c["_view"] = 1 - c["_view"]
        ctx.ocr = rd
        # propose the printing the print itself names, even if visual search missed it
        if rd.number is not None:
            with db.session() as c:
                if rd.set_code:
                    rows = c.execute("SELECT * FROM printings WHERE game_id=? AND set_code=?", (self.game_id, rd.set_code)).fetchall()
                elif rd.total:
                    rows = c.execute("SELECT * FROM printings WHERE game_id=? AND (json_extract(data,'$.printed_size')=? "
                                     "OR json_extract(data,'$.set_card_count')=?)", (self.game_id, rd.total, rd.total)).fetchall()
                else:
                    rows = []
            proposed = [db.printing_row(r) for r in rows if _leading_int(r["collector_number"]) == rd.number][:4]
            self._add(ctx, proposed)
        for c in ctx.cands.values():
            c["evidence"] = ocr_evidence(rd, c)
        # A digit misread ("23" read as "3") can name a real but wrong card. If the title clearly names
        # some other candidate, the number claim is noise: drop it. (A garbled title matches nothing, so
        # it vetoes nothing.)
        best_title = max((c["evidence"]["title"] or 0.0) for c in ctx.cands.values())
        for c in ctx.cands.values():
            ev = c["evidence"]
            if ev["level"] == "strong" and ev["title"] is not None and ev["title"] < 0.5 and best_title >= 0.85:
                ev.update(level="none", contradicts=True, vetoed="title")
        got = [k for k, v in (("number", rd.number), ("set", rd.set_code), ("title", rd.title)) if v]
        return "read " + (", ".join(got) if got else "nothing legible")

    def _check_symbol(self, ctx: _Ctx) -> str:
        band = self.profile.symbol_band
        hires = self._hires(ctx)
        n = 0
        for c in sorted(ctx.cands.values(), key=lambda c: -self._score(c))[:8]:
            full = self.refs.get_full(c["image_path"]) if c.get("image_path") else None
            c["symbol"] = None if full is None else symbol_score(hires[c["_view"]], full, band)
            n += c["symbol"] is not None
        return f"compared {n} symbols"

    # ---------------------------------------------------------------- fusion
    def _score(self, c: dict) -> float:
        base = 0.4 * c["emb_score"] + 0.6 * min(1.0, c["inliers"] / INLIER_FULL_SCORE)
        ev = c.get("evidence")
        if ev:
            base += {"strong": 0.5, "card": 0.15, "weak": 0.05}.get(ev["level"], 0.0) - (0.25 if ev["contradicts"] else 0.0)
        return base

    def _symbol_adjust(self, cands: list[dict]) -> None:
        syms = [c["symbol"] for c in cands if c.get("symbol") is not None]
        if len(syms) < 2:
            return
        mean = float(np.mean(syms))
        for c in cands:
            if c.get("symbol") is not None:
                c["_sym_bonus"] = float(np.clip(SYMBOL_WEIGHT * (c["symbol"] - mean), -0.1, 0.15))

    def _decide(self, ctx: _Ctx, res: MatchResult) -> bool:
        """Rank, set verdict + confidence. Returns True when the ladder may stop."""
        cands = list(ctx.cands.values())
        vis_top = ctx.cands[ctx.visual_top]
        # Printed text naming a DIFFERENT card than the picture needs geometric confirmation to be believed.
        for c in cands:
            ev = c.get("evidence")
            if ev and ev["level"] == "strong" and c["card_key"] != vis_top["card_key"] and c["inliers"] < 25:
                ev.update(level="weak", vetoed="geometry")
        self._symbol_adjust(cands)
        for c in cands:
            c["score"] = round(self._score(c) + c.get("_sym_bonus", 0.0), 4)
        cands.sort(key=lambda c: -c["score"])
        res.candidates = cands
        if not cands:
            res.verdict, res.confident = "no_match", False
            return False
        top = cands[0]
        other_card = next((c for c in cands if c["card_key"] != top["card_key"]), None)
        same_card = [c for c in cands[1:] if c["card_key"] == top["card_key"]]
        card_margin = top["score"] - (other_card["score"] if other_card else 0.0)
        print_margin = top["score"] - (same_card[0]["score"] if same_card else 0.0)
        ev = (top.get("evidence") or {}).get("level")
        geo_conflict = any((c.get("evidence") or {}).get("vetoed") == "geometry" for c in cands)

        # Printings that share the printed number (a foil-only star twin, a "The List" reprint that
        # keeps the original numbering) cannot be told apart by text, so the text must not hide that.
        twin = ev == "strong" and any((c.get("evidence") or {}).get("number") is True
                                      and (c.get("evidence") or {}).get("set") is not False for c in same_card)
        res.ambiguous_printing = bool(same_card) and ((print_margin < 0.08 and ev != "strong") or twin)
        visual_ok = card_margin > 0.12 and top["inliers"] >= 20
        if geo_conflict and ev != "strong":
            res.verdict, res.confident = "conflict", False       # text and picture name different cards
        elif ev == "strong" and top["id"] == vis_top["id"]:
            res.verdict, res.confident = "agree", not res.ambiguous_printing
        elif ev == "strong":
            res.verdict = "ocr_rescue"                           # text settled the printing / found one visual search missed
            res.confident = (top["inliers"] >= 25 or top["card_key"] == vis_top["card_key"]) and not res.ambiguous_printing
        elif ev == "card":
            res.verdict, res.confident = "card_confirmed", visual_ok and not res.ambiguous_printing
        else:
            res.verdict, res.confident = "visual_only", visual_ok and not res.ambiguous_printing
        return res.confident

    def _marked_finish(self, ctx: _Ctx, top: dict) -> FinishGuess | None:
        """The finish as printed on the card, for games that print it. None -> fall back to judging the sheen."""
        box, allowed = self.profile.finish_mark_box, top["finishes"]
        set_code = top.get("set_code")
        if not box or not ctx.det.found or len(allowed) < 2 or not set_code:
            return None
        card = warp_quad(ctx.img, ctx.det.quad, (MARK_W, MARK_H))
        if top["view"]:
            card = cv2.rotate(card, cv2.ROTATE_180)
        x0, y0, x1, y1 = box
        mark = read_mark(card[int(y0 * MARK_H):int(y1 * MARK_H), int(x0 * MARK_W):int(x1 * MARK_W)], len(set_code))
        for spec in self.profile.finish_specs:
            if mark and spec.printed_mark == mark and spec.id in allowed:
                return FinishGuess(spec.id, MARK_CONFIDENCE, None, f"printed {mark} next to the set code")
        return None

    # ---------------------------------------------------------------- main entry
    def identify(self, img: np.ndarray, topk: int = 5, escalate: str = "auto", only: tuple[str, ...] | None = None) -> MatchResult:
        """escalate='auto' stops as soon as sure; 'all' runs every check (for measuring each one).
        only=('geometry',...) restricts the ladder (for ablation experiments)."""
        trace: list[dict] = []

        def step(name, t0, note=""):
            trace.append({"name": name, "ms": round((time.perf_counter() - t0) * 1e3), "note": note})

        t = time.perf_counter()
        det = find_card(img, self.profile.card_aspect)
        step("detect", t, "card found" if det.found else "no card edges; used whole frame")

        t = time.perf_counter()
        views = [det.card, cv2.rotate(det.card, cv2.ROTATE_180)]
        ctx = _Ctx(img, det, views, qvecs=self.embedder.embed_orientations(det.card))
        hits = self.index.search(ctx.qvecs, k=SHORTLIST)
        ids = [self.index.ids[i] for i, _, _ in hits]
        with db.session() as conn:
            rows = {r["id"]: db.printing_row(r) for r in conn.execute(
                f"SELECT * FROM printings WHERE id IN ({','.join('?' * len(ids))})", ids)}
        for (i, emb, view), pid in zip(hits, ids):
            ctx.cands[pid] = {**rows[pid], "emb_score": emb, "_view": view, "inliers": 0}
        step("embedding", t, f"{len(hits)} nearest of {len(self.index.ids)}")

        t = time.perf_counter()
        for c in ctx.cands.values():
            c["inliers"] = self._verify(ctx, c, (c["_view"],))
        ctx.visual_top = max(ctx.cands.values(), key=lambda c: 0.4 * c["emb_score"] + 0.6 * min(1, c["inliers"] / INLIER_FULL_SCORE))["id"]
        step("geometry", t, f"top has {ctx.cands[ctx.visual_top]['inliers']} matching keypoints")

        res = MatchResult(det, views[ctx.cands[ctx.visual_top]["_view"]])
        sure = self._decide(ctx, res)
        for name, fn in self.LADDER:
            if only is not None and name not in only:
                continue
            if sure and escalate != "all":
                break
            t = time.perf_counter()
            note = fn(ctx)
            sure = self._decide(ctx, res)
            step(name, t, note)
            trace[-1]["verdict_after"] = res.verdict

        for c in res.candidates:
            c["sym_bonus"] = round(c.pop("_sym_bonus", 0.0), 4)
        res.visual_top = ctx.visual_top
        res.candidates = res.candidates[:topk] if topk else res.candidates
        res.checks = trace
        res.ocr = ctx.ocr.to_dict() if ctx.ocr else None
        for c in res.candidates:
            c["view"] = c.pop("_view")
        if res.candidates:
            top = res.candidates[0]
            res.card = views[top["view"]]
            t = time.perf_counter()
            ref = self.refs.get(top["image_path"]) if top.get("image_path") else None
            res.finish = (self._marked_finish(ctx, top)
                          or estimate_finish(res.card, ref[0] if ref else None, top["finishes"]))
            full = self.refs.get_full(top["image_path"]) if top.get("image_path") else None
            res.quality = measure_quality(self._hires(ctx)[top["view"]], det, full)
            res.quality["problems"] = quality_problems(res.quality)
            step("finish", t, f"{res.finish.finish} ({res.finish.reason})")
            res.checks = trace
        return res
