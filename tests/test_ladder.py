"""The escalation ladder: cheap checks first, climb only when unsure, and the printed text can
rescue a printing the visual search missed (that is the point of having two independent signals)."""
import cv2, numpy as np, pytest
from jestersvault.vision import ocr as ocr_mod
from jestersvault.vision.detect import CANON_H, CANON_W
from jestersvault.vision.matcher import Matcher
from jestersvault.vision.synth import simulate_photo
from conftest import fake_card

needs_ocr = pytest.mark.skipif(not ocr_mod.available(), reason="OCR engine not installed")


def photo(i, seed=0, size=(2000, 1500)):
    ref = cv2.resize(fake_card(i), (CANON_W * 2, CANON_H * 2), interpolation=cv2.INTER_AREA)
    return simulate_photo(ref, np.random.default_rng(seed), out_size=size)


def test_auto_stops_at_cheap_checks_when_sure(catalogue):
    res = Matcher("mtg").identify(photo(10, 1), escalate="auto")
    ran = [c["name"] for c in res.checks]
    assert ran[:3] == ["detect", "embedding", "geometry"]
    assert res.confident and "ocr" not in ran, f"should not pay for OCR when already sure: {ran}"


@needs_ocr
def test_all_mode_runs_every_check_and_records_the_trail(catalogue):
    res = Matcher("mtg", diagnostics=True).identify(photo(12, 2), escalate="all")
    names = [c["name"] for c in res.checks]
    assert {"detect", "embedding", "geometry", "ocr", "symbol", "finish"} <= set(names)
    assert all("ms" in c and "note" in c for c in res.checks)


@needs_ocr
def test_ocr_reads_the_printed_number_from_a_photo(catalogue):
    # The big number survives a blurred photo; the tiny set code often does not (that is why the
    # ladder never *needs* every field). The set code is checked on a clean render below.
    res = Matcher("mtg").identify(photo(14, 3), escalate="all")
    assert res.ocr["number"] == 14


@needs_ocr
def test_ocr_reads_number_and_set_code_from_a_clean_card(catalogue):
    from jestersvault.games import get_profile
    rd = ocr_mod.read_card(fake_card(14), get_profile("mtg"), {"tst"})
    assert (rd.number, rd.total, rd.set_code) == (14, 150, "tst")


@needs_ocr
def test_printed_text_rescues_a_printing_visual_search_missed(catalogue):
    """Hide the true card from the visual shortlist; the printed number/set must bring it back."""
    m = Matcher("mtg"); truth = "mtg:fake-016"
    real_search = m.index.search
    m.index.search = lambda q, k=10: [h for h in real_search(q, k + 5) if m.index.ids[h[0]] != truth][:k]
    try:
        res = m.identify(photo(16, 4), escalate="auto")
    finally:
        m.index.search = real_search
    assert res.candidates[0]["id"] == truth, [c["id"] for c in res.candidates[:3]]
    assert res.candidates[0].get("injected") is True
    assert "ocr" in [c["name"] for c in res.checks], "an unsure scan must climb to the OCR check"


def test_quality_is_recorded_for_every_scan(catalogue):
    res = Matcher("mtg").identify(photo(18, 5))
    q = res.to_dict()["quality"]
    assert {"blur", "blur_ratio", "glare_pct", "brightness", "card_found"} <= set(q) and isinstance(q["problems"], list)


def test_symbol_check_is_diagnostic_only_by_default(catalogue):
    """It measured as no help, so a normal matcher must not even run it."""
    assert "symbol" not in [n for n, _ in Matcher("mtg").LADDER]
    assert "symbol" in [n for n, _ in Matcher("mtg", diagnostics=True).LADDER]


def test_a_clean_photo_is_not_flagged_for_glare_or_blur(catalogue):
    """REGRESSION: bright white text boxes counted as glare and flat art counted as blur."""
    ref = cv2.resize(fake_card(20), (CANON_W * 2, CANON_H * 2))
    plain = simulate_photo(ref, np.random.default_rng(7), out_size=(2000, 1500))
    q = Matcher("mtg").identify(plain).to_dict()["quality"]
    assert "glare" not in q["problems"] and "blurry" not in q["problems"], q


def test_real_glare_and_blur_are_flagged(catalogue):
    m = Matcher("mtg")
    img = photo(22, 8)
    blurred = cv2.GaussianBlur(img, (0, 0), 14)
    assert "blurry" in m.identify(blurred).to_dict()["quality"]["problems"]
    h, w = img.shape[:2]
    glared = img.copy(); cv2.circle(glared, (w // 2, h // 2), int(w * 0.17), (255, 255, 255), -1)
    assert "glare" in m.identify(glared).to_dict()["quality"]["problems"]
