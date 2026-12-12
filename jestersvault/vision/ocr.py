"""Read the printed text of a card: title, collector number, set code.

This is the *second, independent* signal. Visual matching can confuse reprints that share
artwork; the printed collector number and set code cannot be confused that way. Neither signal
is trusted alone: see evidence.py for how they are cross-checked.

Parsing is deliberately defensive: OCR garbles things, so every field is validated against the
catalogue (a misread set code that isn't a real set is dropped) and carries the OCR confidence.
"""
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

_engine = None
_MIN_CONF = 0.55

LANGS = "EN|DE|FR|IT|ES|PT|JA|KO|RU|ZHS|ZHT|PH|LA|GR|HE|AR|SA"
# set code, then a REQUIRED separator or space, then the language code ("M21· EN", "SLD★EN", "CMR·EN").
# The separator requirement stops title text like "LEADER" parsing as set "LEA" + lang "DE".
_SET_RE = re.compile(rf"(?<![A-Z0-9])([A-Z0-9]{{3,5}})(?:\s*[·•\-\.\*:★☆]\s*|\s+)(?:{LANGS})")
_NUM_RE = re.compile(r"(?<!\d)(\d{1,4})\s*[/:]\s*(\d{1,4})(?!\d)")
_BARE_RE = re.compile(r"^\s*(\d{3,4})\s*([CURMSLTP])?\s*$")        # "336 R" style (no printed total)
_BARE_AFTER_RE = re.compile(r"^\s*[CURMSLTP]\s*(\d{3,4})\s*$")   # "R 0145": modern frames put rarity first
_RARITY = re.compile(r"^[CURMSLTP]$")
_CONFUSIONS = str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2"})
_BOILER = re.compile(r"wizards|illus|™|©|coast|\bTM\b", re.I)


@dataclass
class OcrReading:
    title: str | None = None
    number: int | None = None        # collector number as an integer ("001" -> 1)
    total: int | None = None         # printed set size ("/274"); None for bare numbers
    set_code: str | None = None      # validated against known set codes
    raw: list[str] = field(default_factory=list)

    @property
    def any(self) -> bool:
        return bool(self.title or self.number is not None or self.set_code)

    def to_dict(self) -> dict:
        return {"title": self.title, "number": self.number, "total": self.total,
                "set_code": self.set_code, "raw": self.raw}


def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"Global.log_level": "error"})
    return _engine


def available() -> bool:
    try:
        import rapidocr  # noqa: F401
        return True
    except ImportError:
        return False


def _crop(card: np.ndarray, box) -> np.ndarray:
    h, w = card.shape[:2]
    x0, y0, x1, y1 = box
    return card[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def parse_title(lines: list[tuple[str, float, float]]) -> str | None:
    """lines: (text, confidence, x). Words are split across boxes ("Mana" "Breach"), so join the
    letter-dominated ones left to right; mana-cost glyphs read as digits/garbage and are dropped."""
    words = [(x, t.strip()) for t, c, x in lines if c >= _MIN_CONF
             and sum(ch.isalpha() for ch in t) >= 2 and sum(ch.isalpha() for ch in t) >= 0.6 * len(t.strip())
             and not _BOILER.search(t)]
    words.sort()
    return " ".join(t for _, t in words) or None


def parse_footer(lines: list[str], confs: list[float], known_sets: set[str]) -> tuple[int | None, int | None, str | None]:
    good = [(t.strip(), c) for t, c in zip(lines, confs) if c >= _MIN_CONF and t.strip()]
    number = total = None
    best = None
    for t, _ in good:
        for m in _NUM_RE.finditer(t):
            n, tot = int(m.group(1)), int(m.group(2))
            if tot >= 10 and 1 <= n <= tot * 3 and (best is None or tot > best[1]):
                best = (n, tot)
    if best:
        number, total = best
    else:  # bare "336" + rarity letter (same box or the next one): number known, total unknown
        for k, (t, _) in enumerate(good):
            after = _BARE_AFTER_RE.match(t)
            if after:
                number = int(after.group(1))
                break
            m = _BARE_RE.match(t)
            if m and (m.group(2) or (k + 1 < len(good) and _RARITY.match(good[k + 1][0]))):
                number = int(m.group(1))
                break
    set_code = None
    for t, _ in good:
        for m in _SET_RE.finditer(t.upper()):
            for variant in (m.group(1), m.group(1).translate(_CONFUSIONS)):
                if variant.lower() in known_sets:
                    set_code = variant.lower()
                    break
            if set_code:
                break
        if set_code:
            break
    if set_code is None:   # the code and the language can come back as two separate boxes: "TST", "EN"
        lang_ok = re.compile(rf"^(?:{LANGS})$")
        for k in range(len(good) - 1):
            a, b = re.sub(r"[^A-Z0-9]", "", good[k][0].upper()), re.sub(r"[^A-Z]", "", good[k + 1][0].upper())
            for variant in (a, a.translate(_CONFUSIONS)):
                if 3 <= len(a) <= 5 and variant.lower() in known_sets and lang_ok.match(b):
                    set_code = variant.lower()
                    break
            if set_code:
                break
    return number, total, set_code


def parse_lines(title_lines: list[tuple[str, float, float]], footer_lines: list[tuple[str, float]],
                known_sets: set[str]) -> OcrReading:
    """Pure function (no OCR engine needed) so the parsing rules are unit-testable."""
    num, tot, sc = parse_footer([t for t, _ in footer_lines], [c for _, c in footer_lines], known_sets)
    return OcrReading(title=parse_title(title_lines), number=num, total=tot, set_code=sc,
                      raw=[t for t, _, _ in title_lines] + [t for t, _ in footer_lines])


# Each game registers how its printed number / set code / title are parsed. A new game (Pokemon prints
# "025/165" plus a set symbol, Yu-Gi-Oh prints "LOB-EN001") adds an entry here; nothing else changes.
PARSERS = {"mtg": parse_lines}


def enhance(img: np.ndarray) -> np.ndarray:
    """Local contrast + sharpening before reading. Measured on 60 simulated photos: 26 numbers read
    (25 right, 1 wrong) vs 18 (17 right, 1 wrong) without it; plain sharpening read 30 but 3 wrong."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[..., 0])
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(out, 2.2, cv2.GaussianBlur(out, (0, 0), 1.0), -1.2, 0)


def _read_once(card_hires: np.ndarray, profile, known_sets: set[str], width: int, prep) -> OcrReading:
    """One OCR call over the title strip stacked on the footer strip. Detected text is assigned
    back to its strip by vertical position, so title words and footer text never mix."""
    if prep is not None:
        card_hires = prep(card_hires)
    strips = [s for s in (_crop(card_hires, profile.title_box) if profile.title_box else None,
                          _crop(card_hires, profile.footer_box) if profile.footer_box else None) if s is not None]
    if len(strips) != 2:
        return OcrReading()
    rows, edges, y = [], [], 0
    for st in strips:
        r = cv2.resize(st, (width, max(8, int(st.shape[0] * width / st.shape[1]))), interpolation=cv2.INTER_CUBIC)
        rows += [r, np.full((6, width, 3), 255, np.uint8)]
        y += r.shape[0] + 6
        edges.append(y)
    res = _get_engine()(np.vstack(rows))
    if res is None or res.txts is None:
        return OcrReading()
    title_lines, footer_lines = [], []
    for t, c, box in zip(res.txts, res.scores, res.boxes):
        cy, cx = float(np.mean(box[:, 1])), float(np.mean(box[:, 0]))
        (title_lines if cy < edges[0] else footer_lines).append((t, float(c), cx) if cy < edges[0] else (t, float(c)))
    return PARSERS[getattr(profile, "text_parser", "mtg")](title_lines, footer_lines, known_sets)


def read_card(card_hires: np.ndarray, profile, known_sets: set[str], width: int = 420, retry_enhanced: bool = True) -> OcrReading:
    """Read as-is first (sharp photos read cleanly and sharpening can over-process them). If the collector
    number wasn't read, try once more with local-contrast + sharpening, which on blurry photos read 26
    numbers (25 right, 1 wrong) vs 18 (17 right, 1 wrong) in a 60-photo test. Fields found by either
    attempt are kept, the first attempt winning where both read something."""
    rd = _read_once(card_hires, profile, known_sets, width, None)
    if rd.number is None and retry_enhanced:
        rd2 = _read_once(card_hires, profile, known_sets, width, enhance)
        rd = OcrReading(title=rd.title or rd2.title,
                        number=rd.number if rd.number is not None else rd2.number,
                        total=rd.total if rd.number is not None else rd2.total,
                        set_code=rd.set_code or rd2.set_code, raw=rd.raw + ["|"] + rd2.raw)
    return rd
