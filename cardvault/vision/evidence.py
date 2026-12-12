"""Cross-check what OCR read against each candidate printing.

Evidence is three-valued per field: True (matches), False (contradicts), None (not read /
not applicable). "Not read" is NOT a contradiction: Alpha cards have no number or set code,
and a blurry footer reads as nothing. Only an explicit mismatch counts against a candidate.
"""
import re
import unicodedata
from difflib import SequenceMatcher

from .ocr import OcrReading


def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def title_ratio(ocr_title: str | None, name: str) -> float | None:
    if not ocr_title:
        return None
    a = norm(ocr_title)
    faces = [norm(f) for f in name.split("//")] + [norm(name)]
    return max(SequenceMatcher(None, a, f).ratio() for f in faces if f)


def _leading_int(cn: str | None) -> int | None:
    """Collector numbers come as '219', '219★', '10a', 'CMR-395': the number is the last digit run."""
    runs = re.findall(r"\d+", cn or "")
    return int(runs[-1]) if runs else None


def evaluate(rd: OcrReading, cand: dict) -> dict:
    data = cand.get("data") or {}
    set_ok = None if not rd.set_code else (rd.set_code == (cand.get("set_code") or "").lower())
    num_ok = None if rd.number is None else (rd.number == _leading_int(cand.get("collector_number")))
    tot_ok = None
    sizes = {data.get("printed_size"), data.get("set_card_count")} - {None}
    if rd.total is not None and sizes:
        tot_ok = rd.total in sizes
    tr = title_ratio(rd.title, cand.get("name", ""))

    title_good = tr is not None and tr >= 0.85
    if (set_ok and num_ok) or (num_ok and tot_ok) or (num_ok and title_good) or (set_ok and title_good):
        level = "strong"          # identifies the exact printing
    elif title_good:
        level = "card"            # identifies the card, not which printing
    else:
        level = "none"
    # A mismatch only counts against a candidate when the title doesn't vouch for it: "The List" and
    # promo reprints legitimately print the ORIGINAL set's code, so set != Scryfall's code there.
    contradicts = (not title_good) and ((set_ok is False) or (num_ok is False) or (tot_ok is False and num_ok is not True))
    if contradicts and level == "strong":
        level = "none"
    return {"level": level, "contradicts": bool(contradicts), "set": set_ok, "number": num_ok,
            "total": tot_ok, "title": None if tr is None else round(tr, 2)}
