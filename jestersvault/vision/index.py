"""Brute-force cosine index. At ~100k cards x ~3.8k floats this is one matrix multiply
(tens of ms), so no vector DB is needed until the catalogue spans many games; the class
is the seam where FAISS/pgvector slots in."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .. import config, db
from ..games import get_profile
from .detect import CANON_H, CANON_W
from .features import Embedder


@dataclass
class CardIndex:
    game_id: str
    ids: list[str]
    vecs: np.ndarray          # (N, D) float32
    version: str

    @property
    def path(self):
        return config.INDEX_DIR / f"{self.game_id}.npz"

    def save(self) -> None:
        config.ensure_dirs()
        np.savez_compressed(self.path, vecs=self.vecs, ids=json.dumps(self.ids), version=self.version)

    @classmethod
    def load(cls, game_id: str) -> "CardIndex | None":
        p = config.INDEX_DIR / f"{game_id}.npz"
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=False)
        return cls(game_id, json.loads(str(z["ids"])), z["vecs"], str(z["version"]))

    def score_ids(self, queries: list[np.ndarray], ids: list[str]) -> dict[str, tuple[float, int]]:
        """(best score, which query) for specific printings, e.g. ones OCR proposed."""
        if not hasattr(self, "_pos"):
            self._pos = {i: k for k, i in enumerate(self.ids)}
        rows = [self._pos[i] for i in ids if i in self._pos]
        if not rows:
            return {}
        sims = self.vecs[rows] @ np.stack(queries).T
        return {self.ids[r]: (float(sims[k].max()), int(sims[k].argmax())) for k, r in enumerate(rows)}

    def search(self, queries: list[np.ndarray], k: int = 10) -> list[tuple[int, float, int]]:
        """Best k (row, score, which_query) over all query vectors (e.g. both orientations)."""
        sims = self.vecs @ np.stack(queries).T            # (N, Q)
        best_q = sims.argmax(1)
        best = sims.max(1)
        k = min(k, len(best))
        top = np.argpartition(-best, k - 1)[:k]
        top = top[np.argsort(-best[top])]
        return [(int(i), float(best[i]), int(best_q[i])) for i in top]


def build_index(game_id: str, log=print, workers: int = 4) -> CardIndex:
    emb = Embedder(get_profile(game_id).art_box)
    with db.session() as conn:
        rows = conn.execute(
            "SELECT id, image_path FROM printings WHERE game_id=? AND image_path IS NOT NULL ORDER BY id",
            (game_id,)).fetchall()

    def one(r):
        img = cv2.imread(str(config.IMAGES_DIR / r["image_path"]))
        if img is None:
            return None
        return r["id"], emb.embed(cv2.resize(img, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA))

    with ThreadPoolExecutor(workers) as pool:
        out = [o for o in pool.map(one, rows) if o]
    idx = CardIndex(game_id, [i for i, _ in out], np.stack([v for _, v in out]), emb.version)
    idx.save()
    log(f"  indexed {len(out)} cards ({idx.vecs.shape[1]} dims, {emb.version})")
    return idx
