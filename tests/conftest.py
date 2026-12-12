import atexit, os, shutil, tempfile
# Isolated data dir, set BEFORE jestersvault is imported anywhere. Removed afterwards so tests leave nothing behind.
_TMP = tempfile.mkdtemp(prefix="jestersvault-test-")
os.environ["JESTERSVAULT_DATA"] = _TMP
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)

import json
import cv2
import numpy as np
import pytest

from jestersvault import config, db
from jestersvault.vision.detect import CANON_H, CANON_W
from jestersvault.vision.index import build_index


def fake_card(seed: int) -> np.ndarray:
    """A card-like image: coloured frame, distinctive 'art' blobs, text-ish lines."""
    r = np.random.default_rng(seed)
    img = np.full((680, 488, 3), r.integers(20, 90, 3), np.uint8)
    art = np.zeros((300, 412, 3), np.uint8) + r.integers(0, 255, 3).astype(np.uint8)
    for _ in range(14):
        cv2.circle(art, (int(r.integers(0, 412)), int(r.integers(0, 300))), int(r.integers(15, 80)),
                   tuple(int(x) for x in r.integers(0, 255, 3)), -1)
    img[78:378, 38:450] = art
    for i in range(8):
        cv2.line(img, (50, 420 + i * 28), (int(r.integers(200, 440)), 420 + i * 28), (230, 230, 230), 3)
    cv2.rectangle(img, (0, 0), (487, 679), (10, 10, 10), 14)
    # printed text, laid out like a real card: title strip on top, collector number / set code in the footer
    cv2.putText(img, f"Fake Card {seed}", (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(img, f"{seed:03d}/150 C", (22, 640), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(img, "TST . EN", (22, 668), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    return img


@pytest.fixture(scope="session")
def catalogue():
    """40 fake cards in a temp DB + index, so no network is needed."""
    config.ensure_dirs(); db.init_db()
    (config.IMAGES_DIR / "mtg").mkdir(parents=True, exist_ok=True)
    with db.session() as c:
        c.execute("INSERT OR IGNORE INTO games VALUES ('mtg','Magic: The Gathering')")
        for i in range(40):
            ext = f"fake-{i:03d}"
            cv2.imwrite(str(config.IMAGES_DIR / "mtg" / f"{ext}.jpg"), fake_card(i))
            c.execute("""INSERT INTO printings (id, game_id, external_id, card_key, name, set_code, set_name,
                         collector_number, rarity, finishes, image_path, prices, data)
                         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                      (f"mtg:{ext}", "mtg", ext, f"key{i}", f"Fake Card {i}", "tst", "Test Set", str(i), "common",
                       json.dumps(["nonfoil", "foil"] if i % 2 == 0 else ["nonfoil"]),
                       f"mtg/{ext}.jpg", json.dumps({"usd": "1.50", "usd_foil": "4.00"}), "{}"))
    build_index("mtg", log=lambda *_: None)
    return 40
