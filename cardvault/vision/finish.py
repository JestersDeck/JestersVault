"""Finish (foil / non-foil / etched ...) estimation.

Honest status: this is a v0 *heuristic*, and finish is the genuinely hard part of card
scanning. A single still photo is inherently ambiguous: foil shows up as a smooth,
spatially-varying rainbow/sheen that changes with viewing angle. v0 looks for exactly that:
compare the photo against the clean reference scan and measure how much the colour
(chroma) drifts *non-uniformly* across the card, after discarding any uniform colour cast.
Plain glare changes brightness, not chroma, so it should not trigger it.

What makes it better later (the architecture is already set up for both):
  1. Trained classifier: every committed scan stores (photo, user-confirmed finish), so real
     labelled data accumulates just by using the app.
  2. Multi-frame capture: 2-3 frames at slightly different angles; foil sheen moves, ink doesn't.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# Calibrated on simulated photos only (see scripts/evaluate.py) -> treat as provisional.
# Simulated non-foil tops out near 3.3, simulated foil starts near 18. 6.0 leaves headroom for
# real foils being subtler than the simulation; expect to retune on real photos.
FOIL_THRESHOLD = 6.0


@dataclass
class FinishGuess:
    finish: str
    confidence: float          # 0..1; always capped low when foil vs non-foil is a real choice
    foil_score: float | None
    reason: str

    def to_dict(self) -> dict:
        return {"finish": self.finish, "confidence": round(self.confidence, 2),
                "foil_score": None if self.foil_score is None else round(self.foil_score, 2),
                "reason": self.reason}


def chroma_drift(card: np.ndarray, ref: np.ndarray) -> float:
    """Std-dev of the low-frequency, mean-removed colour difference between photo and reference."""
    h, w = ref.shape[:2]
    card = cv2.resize(card, (w, h), interpolation=cv2.INTER_AREA)
    q = cv2.cvtColor(card, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
    r = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1:]
    sigma = max(h, w) / 14
    diff = cv2.GaussianBlur(q, (0, 0), sigma) - cv2.GaussianBlur(r, (0, 0), sigma)
    # Ignore the outer rim (warp/edge artefacts) when measuring.
    m = int(0.04 * min(h, w))
    diff = diff[m:-m, m:-m]
    diff = diff - diff.mean(axis=(0, 1), keepdims=True)   # drop uniform colour cast / white balance
    return float(np.sqrt((diff ** 2).sum(-1).mean()))


def estimate_finish(card: np.ndarray, ref: np.ndarray | None, allowed: list[str]) -> FinishGuess:
    allowed = allowed or ["nonfoil"]
    if len(allowed) == 1:
        return FinishGuess(allowed[0], 1.0, None, "only finish this printing exists in")
    if ref is None:
        return FinishGuess("nonfoil" if "nonfoil" in allowed else allowed[0], 0.3, None, "no reference image")
    score = chroma_drift(card, ref)
    if score >= FOIL_THRESHOLD:
        foil = "foil" if "foil" in allowed else allowed[-1]
        conf = min(0.85, 0.5 + 0.03 * (score - FOIL_THRESHOLD))
        return FinishGuess(foil, conf, score, "non-uniform colour sheen vs reference")
    conf = min(0.85, 0.5 + 0.08 * (FOIL_THRESHOLD - score))
    return FinishGuess("nonfoil" if "nonfoil" in allowed else allowed[0], conf, score, "colour matches reference")
