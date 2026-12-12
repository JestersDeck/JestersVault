"""Simulate phone photos of a card from its clean reference scan, so recognition can be
measured (and regressions caught) without hand-photographing thousands of cards.
This is an optimistic proxy for real photos: use it for relative comparisons and CI, then
validate on real captures (the app saves every scan for exactly that purpose)."""
import cv2
import numpy as np


def _background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.integers(20, 200, 3).astype(np.float32)
    bg = np.ones((h, w, 3), np.float32) * base
    # low-frequency lighting + fine grain (wood / playmat / table texture)
    low = cv2.resize(rng.normal(0, 25, (4, 4, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = rng.normal(0, 8, (h, w, 3)).astype(np.float32)
    return np.clip(bg + low + grain, 0, 255)


def foil_overlay(card: np.ndarray, rng: np.random.Generator, strength: float | None = None) -> np.ndarray:
    """Rainbow sheen across the card, stronger over dark areas (how foil really reads on camera)."""
    h, w = card.shape[:2]
    ang = rng.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx * np.cos(ang) + yy * np.sin(ang)) / max(h, w)
    hue = ((t * rng.uniform(0.8, 2.0) + rng.uniform(0, 1)) % 1.0) * 179
    hsv = np.stack([hue, np.full_like(hue, 210), np.full_like(hue, 255)], -1).astype(np.uint8)
    rainbow = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    dark = 1.0 - cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] / 255
    a = (strength if strength is not None else rng.uniform(0.18, 0.4)) * (0.5 + dark)
    return np.clip(card.astype(np.float32) * (1 - a) + rainbow * a, 0, 255).astype(np.uint8)


def simulate_photo(ref: np.ndarray, rng: np.random.Generator, foil: bool = False,
                   out_size: tuple[int, int] = (1280, 960), return_quad: bool = False):
    H, W = out_size
    px = H / 1280.0   # blur/noise scale with image size: a bigger photo is not blurrier in relative terms
    card = foil_overlay(ref, rng) if foil else ref.copy()
    ch, cw = card.shape[:2]
    scale = rng.uniform(0.45, 0.75) * H / ch
    card = cv2.resize(card, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ch, cw = card.shape[:2]

    # place with a random in-plane rotation + perspective tilt
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    rot = np.deg2rad(rng.uniform(-30, 30) + rng.choice([0, 0, 0, 180]))
    c, s = np.cos(rot), np.sin(rot)
    cx, cy = rng.uniform(0.4, 0.6) * W, rng.uniform(0.4, 0.6) * H
    pts = []
    for x, y in src - [cw / 2, ch / 2]:
        pts.append([cx + c * x - s * y + rng.normal(0, 0.025) * cw, cy + s * x + c * y + rng.normal(0, 0.025) * ch])
    dst = np.float32(pts)
    M = cv2.getPerspectiveTransform(src, dst)
    bg = _background(H, W, rng)
    mask = cv2.warpPerspective(np.full((ch, cw), 255, np.uint8), M, (W, H))
    # soften the rounded corners a touch
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    warped = cv2.warpPerspective(card, M, (W, H), flags=cv2.INTER_LINEAR)
    m = (mask.astype(np.float32) / 255)[..., None]
    img = warped.astype(np.float32) * m + bg * (1 - m)

    # lighting: gradient, white-balance cast, gamma, glare, blur, noise, JPEG
    gx = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.9, 1.2), W, dtype=np.float32)[None, :, None]
    img *= gx * rng.uniform(0.8, 1.15)
    img *= np.array([rng.uniform(0.9, 1.1), 1.0, rng.uniform(0.9, 1.1)], np.float32)
    img = 255 * (np.clip(img, 0, 255) / 255) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.4:  # specular glare: brightness only
        gy, gxx = rng.uniform(0.3, 0.7) * H, rng.uniform(0.3, 0.7) * W
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        glare = np.exp(-(((xx - gxx) ** 2 + (yy - gy) ** 2) / (2 * (0.12 * W) ** 2)))[..., None]
        img = img + glare * rng.uniform(40, 110) * m
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.8) * px)
    img += rng.normal(0, rng.uniform(1, 5), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 90))])
    out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return (out, dst) if return_quad else out
