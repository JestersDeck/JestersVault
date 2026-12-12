"""Set-symbol check: does the symbol area of the photo look like this candidate's symbol?

The symbol is the one printed mark that differs between reprints sharing artwork. Its height on
the card varies by frame era, so instead of a fixed box we slide the candidate's symbol area
(template) around inside a slightly larger band cut from the photo and keep the best
correlation. Edge maps are compared, not colours: the symbol's colour changes with rarity and
with lighting, its outline does not. Cards without a symbol (Alpha/Beta) simply score None.
"""
import cv2
import numpy as np


def _edges(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 2)).apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def symbol_score(photo_card: np.ndarray, ref_card: np.ndarray, band, margin: int = 14) -> float | None:
    """Both images are 488x680-scale upright cards. Returns correlation in [-1, 1], or None."""
    h, w = ref_card.shape[:2]
    x0, y0, x1, y1 = band
    bx0, by0, bx1, by1 = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
    tpl = _edges(ref_card[by0 + margin:by1 - margin, bx0 + margin:bx1 - margin])
    if tpl.std() < 1e-3:                       # flat area: no symbol here (e.g. Alpha)
        return None
    hh, ww = photo_card.shape[:2]
    search = _edges(photo_card[max(0, by0):min(hh, by1), max(0, bx0):min(ww, bx1)])
    if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
        return None
    return float(cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED).max())
