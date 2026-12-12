"""Find the card in a photo and flatten it to a canonical upright image."""
from dataclasses import dataclass

import cv2
import numpy as np

CANON_W, CANON_H = 320, 448  # 63:88 card aspect


@dataclass
class Detection:
    card: np.ndarray            # canonical BGR crop, CANON_H x CANON_W
    found: bool                 # False -> fell back to using the whole frame
    quad: np.ndarray | None     # 4x2 corners in the original image (tl, tr, br, bl)
    score: float


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Corners in clockwise order (image coords), starting from the top-left-most.
    Sorting by angle around the centre guarantees a consistent winding at any rotation;
    the usual sum/difference trick can duplicate corners near 45 degrees and mirror the warp."""
    pts = pts.reshape(4, 2).astype(np.float32)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]   # y-down => clockwise
    return np.roll(pts, -int(pts.sum(1).argmin()), axis=0)


def _upright(quad: np.ndarray) -> np.ndarray:
    """Rotate corner labels so the top edge is a short side (card portrait)."""
    tl, tr, br, bl = quad
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        return np.array([tr, br, bl, tl], np.float32)
    return quad


def _touches_border(contour: np.ndarray, shape: tuple[int, int], margin: int = 3) -> int:
    """How many frame edges the blob touches. A whole card sitting on a table never
    touches more than one or two; touching 2+ means we found the frame/background (a card that truly fills the frame falls
    back to using the whole image, which is the right behaviour anyway)."""
    x, y, w, h = cv2.boundingRect(contour)
    H, W = shape
    return int(x <= margin) + int(y <= margin) + int(x + w >= W - margin) + int(y + h >= H - margin)


def _edge_support(quad: np.ndarray, grad: np.ndarray, n: int = 40) -> float:
    """0..1: how strongly the quad's boundary sits on real image edges. A card outline does;
    the boundary of a smooth background region (lighting gradient) does not."""
    h, w = grad.shape
    vals = []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        for t in np.linspace(0.05, 0.95, n):
            x, y = (a + (b - a) * t).round().astype(int)
            x, y = np.clip(x, 1, w - 2), np.clip(y, 1, h - 2)
            vals.append(grad[y - 1:y + 2, x - 1:x + 2].max())   # 3x3 max tolerates small offsets
    return float(np.clip(np.mean(vals) / (3.0 * grad.mean() + 1e-6), 0.0, 1.0))


def _score_quad(quad: np.ndarray, contour_area: float, img_area: float, aspect: float) -> float:
    tl, tr, br, bl = quad
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    if min(w, h) < 1:
        return 0.0
    ar = min(w, h) / max(w, h)
    quad_area = cv2.contourArea(quad)
    if quad_area / img_area < 0.06:
        return 0.0
    aspect_fit = max(0.0, 1 - abs(ar - aspect) / 0.25)        # perspective bends the ratio a bit
    fill = min(1.0, contour_area / max(quad_area, 1))          # how rectangular the blob is
    size = min(1.0, (quad_area / img_area) / 0.35)             # prefer the big thing in frame
    return aspect_fit * (fill ** 2) * (0.4 + 0.6 * size)


def _candidate_masks(gray: np.ndarray, bgr: np.ndarray):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.Canny(blur, 40, 120)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k, iterations=3)
    yield closed
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield cv2.morphologyEx(otsu, cv2.MORPH_OPEN, k, iterations=2)
    dark = cv2.morphologyEx(255 - otsu, cv2.MORPH_OPEN, k, iterations=2)
    yield dark
    # Uneven light can defeat brightness alone (on a real photo glare melted one corner of a card into the white
    # paper) while the card's edge is still there to see. So also try "darker than the table" plus everything
    # enclosed by the edge outline, with hairlines (paper creases, table seams) rubbed away: the two lose
    # different parts of a card, and together they keep all four corners.
    outer, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = cv2.drawContours(np.zeros_like(gray), outer, -1, 255, -1)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    yield cv2.bitwise_or(filled, dark)
    # Saturation separates a coloured card from a plain table; a good third opinion.
    sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    _, sm = cv2.threshold(cv2.GaussianBlur(sat, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield cv2.morphologyEx(sm, cv2.MORPH_CLOSE, k, iterations=2)


HIRES_W, HIRES_H = 488, 680  # same scale as the reference scans: right size for reading text


def warp_quad(img: np.ndarray, quad: np.ndarray, size: tuple[int, int] = (HIRES_W, HIRES_H)) -> np.ndarray:
    """Flatten the card from the ORIGINAL full-resolution photo (not the downscaled copy used
    for detection), so small print like the collector number keeps its detail."""
    w, h = size
    qw = np.linalg.norm(quad[1] - quad[0])
    if qw > 2.0 * w:  # pre-shrink with proper area averaging; warpPerspective alone would alias
        f = 1.5 * w / qw
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        quad = quad * f
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_AREA)


def find_card(img: np.ndarray, aspect: float = 63 / 88) -> Detection:
    h0, w0 = img.shape[:2]
    scale = 800 / max(h0, w0) if max(h0, w0) > 800 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    img_area = small.shape[0] * small.shape[1]
    gx = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, 0, 1)
    grad = cv2.magnitude(gx, gy)

    best, best_score = None, 0.0
    for mask in _candidate_masks(gray, small):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            area = cv2.contourArea(c)
            if area / img_area < 0.06:
                break
            hull = cv2.convexHull(c)
            if _touches_border(hull, small.shape[:2]) >= 2:
                continue
            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            quad = approx.reshape(4, 2) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
            quad = order_quad(quad)
            sc = _score_quad(quad, cv2.contourArea(hull), img_area, aspect)
            sc *= 0.4 + 0.6 * _edge_support(quad, grad)
            if sc > best_score:
                best, best_score = quad, sc

    if best is None or best_score < 0.25:
        card = cv2.resize(img, (CANON_W, CANON_H), interpolation=cv2.INTER_AREA)
        return Detection(card, False, None, best_score)

    best = _upright(best)
    dst = np.array([[0, 0], [CANON_W - 1, 0], [CANON_W - 1, CANON_H - 1], [0, CANON_H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(best, dst)
    card = cv2.warpPerspective(small, M, (CANON_W, CANON_H), flags=cv2.INTER_AREA)
    return Detection(card, True, best / scale, best_score)
