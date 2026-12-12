"""Read the small printed mark between the set code and the language ("ECC * EN").

Some games print the finish on the card. Magic (2015 frames on) puts a star there on foils and a dot on
non-foils, which is far better evidence than judging colour from one photo. WHERE the line is and what
each mark means are game data (GameProfile.finish_mark_box, FinishSpec.printed_mark); this module only
answers "is it a dot or a star?", and says nothing (None) unless the line has exactly the expected shape.
"""
import cv2
import numpy as np

MARK_W, MARK_H = 976, 1360   # card size to flatten to: the mark is only a few pixels on a smaller one


def _masks(crop: np.ndarray):
    """Two ways of separating print from card: one global threshold, and a local one for dim tinted foil
    print that a global threshold loses against the brighter parts of the crop."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    dark_print = float(np.median(gray)) > 127     # black on a light border, instead of white on black
    if dark_print:
        gray = 255 - gray
    yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    yield cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -18)


def _lines(bw: np.ndarray):
    """Text blobs of the crop grouped into printed lines, each left to right, as (x, y, w, h, mask)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 8 and 4 <= h <= 34 and w <= 60:
            blobs.append((x, y, w, h, labels[y:y + h, x:x + w] == i))
    lines = []
    for letter in sorted((b for b in blobs if b[3] >= 12), key=lambda b: b[0]):
        cy = letter[1] + letter[3] / 2
        line = next((l for l in lines if abs(l["cy"] - cy) < 8 + 0.12 * (letter[0] - l["x"])), None)  # may be tilted
        if line is None:
            line = {"blobs": [], "cy": cy}
            lines.append(line)
        line["blobs"].append(letter)
        line["cy"], line["x"] = cy, letter[0]
    for l in lines:              # now add the small marks (too short to start or steer a line)
        cap = float(np.median([b[3] for b in l["blobs"]]))
        for b in blobs:
            if b[3] >= 12:
                continue
            near = [a for a in l["blobs"] if a[3] >= 12 and abs(a[0] - b[0]) < 2.5 * cap]
            if near and any(abs((a[1] + a[3] / 2) - (b[1] + b[3] / 2)) < 0.35 * cap for a in near):
                l["blobs"].append(b)
        l["blobs"].sort(key=lambda b: b[0])
    return [l["blobs"] for l in lines]


def _mirror_symmetry(mask: np.ndarray) -> float:
    m = mask.astype(bool)
    f = m[:, ::-1]
    return float((m & f).sum() / max(1, (m | f).sum()))


def _read(bw: np.ndarray, n: int) -> str | None:
    """Anchored on the language letters after the mark: dim foil print often breaks the set code's letters."""
    for line in _lines(bw):
        for i in range(1, len(line)):
            prev, mark = line[i - 1], line[i]
            lang = [b for b in line[i + 1:] if b[3] >= 12][:2]      # skip fragments of broken letters
            if len(lang) < 2:
                continue
            cap = float(np.median([b[3] for b in lang]))
            if cap < 12 or any(abs(b[3] - cap) > 0.3 * cap for b in lang):
                continue
            before = mark[0] - (prev[0] + prev[2])
            after = lang[0][0] - (mark[0] + mark[2])
            if not (0.35 * cap <= min(before, after) and max(before, after) <= 1.2 * cap):   # one word space each side
                continue
            if not 2.5 * cap <= mark[0] - line[0][0] <= 1.7 * n * cap:   # as far in as an n-letter set code
                continue
            w, h = mark[2], mark[3]
            if not 0.6 <= w / h <= 1.6:
                continue
            if max(w, h) <= 0.55 * cap:
                return "dot"
            m = mark[4]
            tip = m[:max(2, h // 8)].any(axis=0).sum() / w   # a star starts with a point; E, B, D with a bar
            if h >= 0.6 * cap and tip <= 0.5 and _mirror_symmetry(m) >= 0.55:
                return "star"
    return None


def read_mark(crop: np.ndarray, set_code_len: int) -> str | None:
    """'dot', 'star' or None, from a crop holding the set-code line of a MARK_W x MARK_H card."""
    seen = {_read(bw, set_code_len) for bw in _masks(crop)} - {None}
    return seen.pop() if len(seen) == 1 else None      # the two readings disagreeing is not evidence
