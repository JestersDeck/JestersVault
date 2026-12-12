"""Photo-quality measurements, taken at scan time and judged against the matched reference scan.

When a scan is later corrected, the first question is "was it a bad photo or a bad model?".
Recording these alongside every scan lets the diagnosis step answer from data, and lets the UI
ask for a retake when the photo itself is the problem.

Absolute thresholds mislead on cards: a white text box is "bright" with no glare at all, and a
flat-art basic land has little detail even in a razor-sharp photo. So glare and blur are measured
RELATIVE to the matched reference: glare = bright where the card should not be bright; blur = detail
lost compared with what this card's own scan has.
"""
import cv2
import numpy as np


def _lap_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _edge_strength(img: np.ndarray) -> float:
    """Strong-edge level at half scale. Laplacian variance proved useless for comparing a photo with
    a scan (it is dominated by fine print texture that any downsampling removes: ordinary photos and badly
    blurred ones both scored ~0). Calibrated on 40 photos: ordinary p10 0.67, blur s=4 median 0.63,
    s=8 median 0.43, s=14 median 0.31, as a photo/reference ratio."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (244, 340), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.0)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return float(np.percentile(m, 90))


def measure(card_hires: np.ndarray, detection, ref_hires: np.ndarray | None = None) -> dict:
    gray = cv2.cvtColor(card_hires, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(card_hires, cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 2] >= 245) & (hsv[..., 1] < 50)
    q = {
        "blur": round(_lap_var(gray), 1),
        "brightness": round(float(gray.mean()), 1),
        "contrast": round(float(gray.std()), 1),
        "card_found": bool(detection.found),
        "edge_support": round(float(detection.score), 2),
    }
    if ref_hires is not None:
        ref_gray = cv2.cvtColor(ref_hires, cv2.COLOR_BGR2GRAY)
        ref_v = cv2.GaussianBlur(cv2.cvtColor(ref_hires, cv2.COLOR_BGR2HSV)[..., 2], (0, 0), 6)
        q["glare_pct"] = round(100 * float((bright & (ref_v < 215)).mean()), 2)
        q["blur_ratio"] = round(_edge_strength(card_hires) / max(_edge_strength(ref_hires), 1e-6), 2)   # 1.0 = as sharp as the scan
    else:
        q["glare_pct"] = None
        q["blur_ratio"] = None
    if detection.quad is not None:
        q["card_px_width"] = int(np.linalg.norm(detection.quad[1] - detection.quad[0]))
    return q


def problems(q: dict) -> list[str]:
    """Plain-language reasons a retake would likely help."""
    out = []
    if q.get("blur_ratio") is not None and q["blur_ratio"] < 0.45:
        out.append("blurry")
    if q.get("glare_pct") is not None and q["glare_pct"] > 3:
        out.append("glare")
    if q.get("brightness", 120) < 55:
        out.append("too dark")
    if not q.get("card_found", True):
        out.append("card edges not found")
    if q.get("card_px_width", 9999) < 350:
        out.append("card too small in frame")
    return out
