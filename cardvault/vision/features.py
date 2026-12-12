"""Card -> fixed-length descriptor.

Version 1 is deliberately classical (CLAHE-normalised luma thumbnails + HOG + a little
chroma), so it runs anywhere with no model downloads, and is fully swappable: anything
with `.version` and `.embed(card_bgr) -> unit float32 vector` can replace `Embedder`
(a trained CNN exported to ONNX is the planned upgrade). The index records the embedder
version so a stale index is detected instead of silently mismatching.
"""
import cv2
import numpy as np

from .detect import CANON_H, CANON_W

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
_hog_art = cv2.HOGDescriptor((64, 48), (16, 16), (8, 8), (8, 8), 9)
_hog_full = cv2.HOGDescriptor((64, 88), (16, 16), (8, 8), (8, 8), 9)


def _unit(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else v


def _lab(card: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(card, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])  # evens out lighting differences between photos
    return lab


def _descriptor(region_lab: np.ndarray, thumb: tuple[int, int], chroma: tuple[int, int], hog, hog_size) -> np.ndarray:
    l = region_lab[..., 0]
    parts = [
        _unit(cv2.resize(l, thumb, interpolation=cv2.INTER_AREA)),
        0.5 * _unit(cv2.resize(region_lab[..., 1:], chroma, interpolation=cv2.INTER_AREA)),
        _unit(hog.compute(cv2.resize(l, hog_size, interpolation=cv2.INTER_AREA))),
    ]
    return _unit(np.concatenate(parts))


class Embedder:
    version = "classical-v1"

    def __init__(self, art_box: tuple[float, float, float, float], w_art: float = 0.6, w_full: float = 0.4):
        self.art_box, self.w_art, self.w_full = art_box, w_art, w_full

    def embed(self, card: np.ndarray) -> np.ndarray:
        card = cv2.resize(card, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
        lab = _lab(card)
        x0, y0, x1, y1 = self.art_box
        art = lab[int(y0 * CANON_H):int(y1 * CANON_H), int(x0 * CANON_W):int(x1 * CANON_W)]
        a = _descriptor(art, (40, 30), (10, 8), _hog_art, (64, 48))
        f = _descriptor(lab, (32, 44), (8, 11), _hog_full, (64, 88))
        # One dot product == w_art*cos(art) + w_full*cos(full)
        return np.concatenate([np.sqrt(self.w_art) * a, np.sqrt(self.w_full) * f]).astype(np.float32)

    def embed_orientations(self, card: np.ndarray) -> list[np.ndarray]:
        """Upright and upside-down: a photo can land either way up and we can't tell yet."""
        return [self.embed(card), self.embed(cv2.rotate(card, cv2.ROTATE_180))]
