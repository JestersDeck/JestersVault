"""Regressions for what the first real phone photos got wrong: a corner lost to glare, modern collector lines
("R 0145") never read, a readable title nobody searched for, and a printed foil star nobody looked at."""
import cv2
import numpy as np

from jestersvault.games import get_profile
from jestersvault.vision.detect import CANON_H, CANON_W, find_card
from jestersvault.vision.mark import MARK_H, MARK_W, read_mark
from jestersvault.vision.matcher import Matcher, _Ctx
from jestersvault.vision.ocr import OcrReading, parse_footer


def test_corner_lost_to_glare_is_still_outlined():
    h, w = 1600, 1200
    img = np.full((h, w, 3), 200, np.uint8)
    true = np.array([[220, 200], [1000, 210], [1010, 1300], [210, 1295]])
    cv2.fillPoly(img, [true], (25, 25, 25))
    # glare: a wedge down the right side fades to the brightness of the table, leaving only a faint edge
    glare = np.array([[800, 207], [1000, 210], [1010, 1270]])
    cv2.fillPoly(img, [glare], (215, 215, 215))
    cv2.polylines(img, [true], True, (150, 150, 150), 5)
    cv2.line(img, (600, 1300), (600, h - 1), (120, 120, 120), 3)     # creases in the paper that run off
    cv2.line(img, (1006, 900), (w - 1, 900), (120, 120, 120), 3)     # two sides of the photo
    det = find_card(img)
    assert det.found
    assert np.abs(det.quad - true).max() < 30, det.quad


def test_rarity_before_number_is_read():
    assert parse_footer(["R 0145", "ECC • EN"], [0.9, 0.9], {"ecc"}) == (145, None, "ecc")


def _line(mark: str, text_before: str = "ECC", text_after: str = "EN") -> np.ndarray:
    img = np.full((108, 410, 3), 15, np.uint8)
    put = lambda s, x: cv2.putText(img, s, (x, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_8)
    put(text_before, 20)
    x = 20 + cv2.getTextSize(text_before, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0] + 9
    if mark == "dot":
        cv2.circle(img, (x + 3, 62), 3, (235, 235, 235), -1)
        x += 7
    else:
        ang = np.arange(10) * np.pi / 5 - np.pi / 2
        rad = np.where(np.arange(10) % 2, 3.5, 9.0)
        cv2.fillPoly(img, [np.int32(np.c_[x + 9 + rad * np.cos(ang), 62 + rad * np.sin(ang)])], (235, 235, 235))
        x += 18
    put(text_after, x + 9)
    return img


def test_printed_finish_mark():
    assert read_mark(_line("dot"), 3) == "dot"
    assert read_mark(_line("star"), 3) == "star"
    plain = np.full((108, 410, 3), 15, np.uint8)
    cv2.putText(plain, "R 0061  2026", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2)
    assert read_mark(plain, 3) is None          # digits are not a mark: say nothing rather than guess


def test_printed_star_beats_the_colour_guess(catalogue):
    m = Matcher("mtg", use_ocr=False)
    card = np.full((MARK_H, MARK_W, 3), 15, np.uint8)
    x0, y0 = [int(v) for v in np.multiply(get_profile("mtg").finish_mark_box[:2], (MARK_W, MARK_H))]
    line = _line("star")
    card[y0:y0 + line.shape[0], x0:x0 + line.shape[1]] = line[:MARK_H - y0]
    photo = cv2.copyMakeBorder(card, 150, 150, 150, 150, cv2.BORDER_CONSTANT, value=(225, 225, 225))
    det = find_card(photo)
    assert det.found
    top = {"finishes": ["nonfoil", "foil"], "set_code": "ecc", "view": 0}
    guess = m._marked_finish(_Ctx(photo, det, []), top)
    assert guess and guess.finish == "foil" and guess.confidence < 0.8      # still left for the user to confirm
    assert m._marked_finish(_Ctx(photo, det, []), {**top, "finishes": ["nonfoil"]}) is None


def test_readable_title_finds_the_card_when_the_picture_cannot(catalogue):
    m = Matcher("mtg")
    noise = np.random.default_rng(0).integers(0, 255, (CANON_H, CANON_W, 3), np.uint8)
    ctx = _Ctx(noise, find_card(noise), [noise, cv2.rotate(noise, cv2.ROTATE_180)],
               qvecs=m.embedder.embed_orientations(noise), ocr=OcrReading(title="Fake Cord 27"))
    ctx.cands = {"other": {"inliers": 3}}
    m._check_name(ctx)
    assert "mtg:fake-027" in ctx.cands
