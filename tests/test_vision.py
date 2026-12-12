import cv2, numpy as np
from jestersvault import config
from jestersvault.vision.detect import CANON_H, CANON_W, find_card
from jestersvault.vision.matcher import Matcher
from jestersvault.vision.synth import simulate_photo
from conftest import fake_card


def ref(i):
    return cv2.resize(fake_card(i), (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)


def test_detector_ignores_frame_sized_blobs(catalogue):
    """Regression: the whole portrait frame used to be 'found' as the card."""
    rng = np.random.default_rng(0)
    photo, gt = simulate_photo(ref(3), rng, return_quad=True)
    d = find_card(photo)
    assert d.found
    area = cv2.contourArea(d.quad.astype(np.float32)) / (photo.shape[0] * photo.shape[1])
    assert area < 0.8, "quad should be the card, not the whole frame"


def test_identifies_card_from_simulated_photos(catalogue):
    m = Matcher("mtg"); rng = np.random.default_rng(1); hits = 0
    for i in range(0, 40, 4):
        res = m.identify(simulate_photo(ref(i), rng))
        hits += res.candidates[0]["id"] == f"mtg:fake-{i:03d}"
    assert hits >= 9, f"only {hits}/10 identified"


def test_upside_down_photo(catalogue):
    m = Matcher("mtg")
    res = m.identify(cv2.rotate(simulate_photo(ref(7), np.random.default_rng(2)), cv2.ROTATE_180))
    assert res.candidates[0]["id"] == "mtg:fake-007"


def test_single_finish_printing_is_not_guessed(catalogue):
    m = Matcher("mtg")
    res = m.identify(simulate_photo(ref(5), np.random.default_rng(3)))   # odd ids are nonfoil-only
    assert res.finish.finish == "nonfoil" and res.finish.confidence == 1.0


def test_foil_overlay_scores_higher_than_plain(catalogue):
    from jestersvault.vision.finish import chroma_drift
    from jestersvault.vision.synth import foil_overlay
    r = ref(2); rng = np.random.default_rng(4)
    assert chroma_drift(foil_overlay(r, rng), r) > 3 * max(chroma_drift(r, r), 1.0)


def test_detector_never_mirrors_at_any_rotation(catalogue):
    """Regression: corner ordering used to flip/duplicate corners at some angles, so a
    perfectly visible card was warped wrongly and then 'recognised' as the wrong card."""
    r = ref(9)
    for deg in range(0, 360, 15):
        h, w = 900, 700
        canvas = np.full((h, w, 3), (90, 120, 60), np.uint8)
        M = cv2.getRotationMatrix2D((CANON_W / 2, CANON_H / 2), deg, 1.0)   # spin about the card's centre
        M[:, 2] += [(w - CANON_W) / 2, (h - CANON_H) / 2]                    # ...then centre it in frame
        mask = cv2.warpAffine(np.full((CANON_H, CANON_W), 255, np.uint8), M, (w, h))
        warped = cv2.warpAffine(r, M, (w, h))
        photo = np.where(mask[..., None] > 0, warped, canvas)
        d = find_card(photo)
        assert d.found, f"not found at {deg} deg"
        # upright or exactly upside-down is fine; mirrored/twisted is not
        err = min(np.abs(d.card.astype(int) - r).mean(),
                  np.abs(cv2.rotate(d.card, cv2.ROTATE_180).astype(int) - r).mean())
        assert err < 25, f"warp wrong at {deg} deg (err {err:.0f})"
