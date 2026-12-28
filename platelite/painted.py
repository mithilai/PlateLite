# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Sign-painter block letters, drawn from strokes instead of a font file.

Yellow commercial plates are often painted by hand with a flat brush: square or
corner-cut shapes, flat-topped A, open 4, uneven spacing. One random style is
drawn per plate and every character varies slightly within it.
"""

import math

import cv2
import numpy as np

# Glyph box: x 0..4, y 0..6 (down). "c" strokes have their corners cut or rounded, "s" strokes stay sharp.
_ZERO = [("c", [(2, 0), (4, 0), (4, 6), (0, 6), (0, 0), (2, 0)])]
GLYPHS = {
    "0": [_ZERO], "O": [_ZERO],
    "1": [[("s", [(1.4, 0), (1.4, 6)]), ("s", [(0, 1.4), (1.4, 0)])],
          [("s", [(1.2, 0), (1.2, 6)]), ("s", [(0.2, 0.5), (1.2, 0)])],
          [("s", [(0, 0), (0, 6)])],
          [("s", [(1.4, 0), (1.4, 6)]), ("s", [(0.1, 1.2), (1.4, 0)]), ("s", [(0.1, 6), (2.7, 6)])]],
    "2": [[("c", [(0, 1.4), (0, 0), (4, 0), (4, 2.7)]), ("s", [(4, 2.7), (0, 6)]), ("s", [(0, 6), (4, 6)])],
          [("c", [(0, 1.2), (0, 0), (4, 0), (4, 3), (0, 3), (0, 6)]), ("s", [(0, 6), (4, 6)])]],
    "3": [[("c", [(0, 1.2), (0, 0), (4, 0), (4, 2.9), (1.3, 2.9)]), ("c", [(1.3, 2.9), (4, 2.9), (4, 6), (0, 6), (0, 4.8)])],
          [("s", [(0, 0), (4, 0)]), ("s", [(4, 0), (1.8, 2.5)]), ("c", [(1.8, 2.5), (4, 2.5), (4, 6), (0, 6), (0, 4.8)])]],
    "4": [[("s", [(3, 0), (0, 4.2)]), ("s", [(0, 4.2), (4.3, 4.2)]), ("s", [(3, 0), (3, 6)])],
          [("s", [(1.2, 0), (0, 4)]), ("s", [(0, 4), (4.2, 4)]), ("s", [(3, 2.2), (3, 6)])],
          [("s", [(0, 0), (0, 3.6)]), ("s", [(0, 3.6), (4, 3.6)]), ("s", [(3.2, 0), (3.2, 6)])]],
    "5": [[("s", [(4, 0), (0.2, 0)]), ("s", [(0.2, 0), (0.2, 2.6)]), ("c", [(0.2, 2.6), (4, 2.6), (4, 6), (0, 6), (0, 4.8)])]],
    "6": [[("c", [(4, 1.2), (4, 0), (0, 0), (0, 6), (4, 6), (4, 2.8), (0, 2.8)])],
          [("s", [(3, 0), (0, 3.6)]), ("c", [(0, 3.6), (0, 6), (4, 6), (4, 2.9), (0.6, 2.9)])]],
    "7": [[("s", [(0, 0), (4, 0)]), ("s", [(4, 0), (1.4, 6)])],
          [("s", [(0, 0), (4, 0)]), ("s", [(4, 0), (4, 1.4)]), ("s", [(4, 1.4), (1.8, 6)])]],
    "8": [[("c", [(2, 0), (3.8, 0), (3.8, 2.9), (0.2, 2.9), (0.2, 0), (2, 0)]), ("c", [(2, 2.9), (4, 2.9), (4, 6), (0, 6), (0, 2.9), (2, 2.9)])]],
    "9": [[("c", [(0, 4.8), (0, 6), (4, 6), (4, 0), (0, 0), (0, 3.2), (4, 3.2)])]],
    "A": [[("s", [(0, 6), (2, 0)]), ("s", [(2, 0), (4, 6)]), ("s", [(0.8, 4), (3.2, 4)])],
          [("c", [(0, 6), (0, 0), (4, 0), (4, 6)]), ("s", [(0, 3.5), (4, 3.5)])],
          [("c", [(0, 6), (0, 0), (4, 0), (4, 6)]), ("s", [(0, 3), (4, 3)])],
          [("s", [(0, 6), (1.2, 0)]), ("s", [(1.2, 0), (2.8, 0)]), ("s", [(2.8, 0), (4, 6)]), ("s", [(0.5, 3.9), (3.5, 3.9)])]],
    "B": [[("s", [(0, 0), (0, 6)]), ("c", [(0, 0), (3.7, 0), (3.7, 2.9), (0, 2.9)]), ("c", [(0, 2.9), (4, 2.9), (4, 6), (0, 6)])]],
    "C": [[("c", [(4, 1.4), (4, 0), (0, 0), (0, 6), (4, 6), (4, 4.6)])]],
    "D": [[("s", [(0, 0), (0, 6)]), ("c", [(0, 0), (4, 0), (4, 6), (0, 6)])]],
    "E": [[("s", [(4, 0), (0, 0)]), ("s", [(0, 0), (0, 6)]), ("s", [(0, 6), (4, 6)]), ("s", [(0, 2.9), (3.2, 2.9)])]],
    "F": [[("s", [(4, 0), (0, 0)]), ("s", [(0, 0), (0, 6)]), ("s", [(0, 2.9), (3.2, 2.9)])]],
    "G": [[("c", [(4, 1.4), (4, 0), (0, 0), (0, 6), (4, 6), (4, 3.3)]), ("s", [(4, 3.3), (2.2, 3.3)])],
          [("c", [(4, 1.4), (4, 0), (0, 0), (0, 6), (4, 6)]), ("s", [(4, 6), (4, 3.3)]), ("s", [(4, 3.3), (2.4, 3.3)])]],
    "H": [[("s", [(0, 0), (0, 6)]), ("s", [(4, 0), (4, 6)]), ("s", [(0, 3), (4, 3)])]],
    "I": [[("s", [(0, 0), (0, 6)])], [("s", [(1, 0), (1, 6)]), ("s", [(0, 0), (2, 0)]), ("s", [(0, 6), (2, 6)])]],
    "J": [[("c", [(3.4, 0), (3.4, 6), (0, 6), (0, 4.4)])],
          [("c", [(3, 0), (3, 6), (0, 6), (0, 4.6)]), ("s", [(1.4, 0), (4, 0)])]],
    "K": [[("s", [(0, 0), (0, 6)]), ("s", [(4, 0), (0, 3.6)]), ("s", [(1.4, 2.5), (4, 6)])],
          [("s", [(0, 0), (0, 6)]), ("s", [(3.6, 0), (0.6, 3)]), ("s", [(0.6, 3), (3.8, 6)])]],
    "L": [[("s", [(0, 0), (0, 6)]), ("s", [(0, 6), (3.6, 6)])]],
    "M": [[("s", [(0, 6), (0, 0)]), ("s", [(0, 0), (2.3, 3.6)]), ("s", [(2.3, 3.6), (4.6, 0)]), ("s", [(4.6, 0), (4.6, 6)])],
          [("s", [(0, 6), (0.5, 0)]), ("s", [(0.5, 0), (2.4, 5.4)]), ("s", [(2.4, 5.4), (4.3, 0)]), ("s", [(4.3, 0), (4.8, 6)])]],
    "N": [[("s", [(0, 6), (0, 0)]), ("s", [(0, 0), (4, 6)]), ("s", [(4, 6), (4, 0)])]],
    "P": [[("s", [(0, 0), (0, 6)]), ("c", [(0, 0), (4, 0), (4, 3.3), (0, 3.3)])]],
    "Q": [[*_ZERO, ("s", [(2.4, 4.2), (4.4, 6.6)])]],
    "R": [[("s", [(0, 0), (0, 6)]), ("c", [(0, 0), (4, 0), (4, 3.1), (0, 3.1)]), ("s", [(1.8, 3.1), (4, 6)])],
          [("s", [(0, 0), (0, 6)]), ("c", [(0, 0), (3.8, 0), (3.8, 2.9), (0, 2.9)]), ("c", [(2, 2.9), (4, 2.9), (4, 6)])]],
    "S": [[("c", [(4, 1.2), (4, 0), (0, 0), (0, 2.9), (4, 2.9), (4, 6), (0, 6), (0, 4.8)])]],
    "T": [[("s", [(0, 0), (4, 0)]), ("s", [(2, 0), (2, 6)])]],
    "U": [[("c", [(0, 0), (0, 6), (4, 6), (4, 0)])]],
    "V": [[("s", [(0, 0), (2, 6)]), ("s", [(2, 6), (4, 0)])]],
    "W": [[("s", [(0, 0), (1.2, 6)]), ("s", [(1.2, 6), (2.5, 1.6)]), ("s", [(2.5, 1.6), (3.8, 6)]), ("s", [(3.8, 6), (5, 0)])]],
    "X": [[("s", [(0, 0), (4, 6)]), ("s", [(4, 0), (0, 6)])]],
    "Y": [[("s", [(0, 0), (2, 3)]), ("s", [(4, 0), (2, 3)]), ("s", [(2, 3), (2, 6)])]],
    "Z": [[("s", [(0, 0), (4, 0)]), ("s", [(4, 0), (0, 6)]), ("s", [(0, 6), (4, 6)])]],
}
UNIT = 24  # pixels per grid unit


def _cut_corners(pts, cut, rounds):
    """Replace every inner corner with a short diagonal, then optionally smooth it."""
    pts = np.asarray(pts, np.float64)
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u, v = a - b, c - b
        lu, lv = np.hypot(*u), np.hypot(*v)
        # A corner may use up to half of each neighbouring edge.
        out += [b + u / lu * min(cut, lu * 0.5), b + v / lv * min(cut, lv * 0.5)]
    pts = np.array([*out, pts[-1]])
    for _ in range(rounds):
        q, r = pts[:-1] * 0.75 + pts[1:] * 0.25, pts[:-1] * 0.25 + pts[1:] * 0.75
        pts = np.vstack([pts[:1], np.stack([q, r], 1).reshape(-1, 2)[1:-1], pts[-1:]])
    return pts


class PaintedStyle:
    """Letter shapes shared by one plate."""

    def __init__(self, rng):
        self.cut = rng.uniform(0.55, 1.7)
        self.rounds = rng.choice([0, 0, 1, 2])
        self.thick = rng.uniform(0.75, 1.5)
        self.contrast = rng.uniform(0.65, 1.15)  # thickness of horizontal strokes relative to vertical ones
        self.width = rng.uniform(0.72, 1.2)
        self.wobble = rng.choice([0.0, 0.05, 0.1, 0.16])
        self.square = rng.random() < 0.6  # flat brush ends
        self.form = {c: rng.randrange(len(v)) for c, v in GLYPHS.items()}

    def glyph(self, ch, rng):
        """Tight-width alpha mask, 6 units tall plus stroke width."""
        t = self.thick * UNIT
        pad = int(t) + 8
        strokes = GLYPHS[ch][self.form[ch]]
        right = max(p[0] for _, s in strokes for p in s) * self.width * UNIT
        h, w = int(6.7 * UNIT + 2 * pad), int(right + 2 * pad)
        m = np.zeros((h, w), np.uint8)
        k = max(1.0, t * self.contrast)
        for kind, pts in strokes:
            p = _cut_corners(pts, self.cut, self.rounds) if kind == "c" else np.asarray(pts, np.float64)
            p = p * (self.width * UNIT, UNIT) + pad + np.array([rng.gauss(0, self.wobble * UNIT) for _ in range(2)])
            for i, (a, b) in enumerate(zip(p[:-1], p[1:])):
                self._stroke(m, a, b, t, k, square=self.square and len(p) == 2)
                if self.square and len(p) > 2:  # flat brush at the two ends only, so bends stay smooth
                    for on, q, o in ((i == 0, a, b), (i == len(p) - 2, b, a)):
                        if on:
                            self._stroke(m, q, q + (o - q) * 0.5, t, k, square=True)
        xs = np.where(m.any(0))[0]
        return m[:, xs.min() : xs.max() + 1], pad

    def _stroke(self, m, a, b, tv, th, square):
        d = b - a
        n = math.hypot(*d) or 1.0
        width = (abs(d[1]) * tv + abs(d[0]) * th) / (abs(d[0]) + abs(d[1]) + 1e-6)
        if square:
            u = d / n * width * 0.42  # overlap neighbouring strokes so that joints stay closed
            s = np.array([-d[1], d[0]]) / n * width / 2
            q = np.array([a - u + s, b + u + s, b + u - s, a - u - s])
            cv2.fillConvexPoly(m, np.round(q * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
        else:
            cv2.line(m, tuple(int(v) for v in np.round(a * 16)), tuple(int(v) for v in np.round(b * 16)), 255, max(1, round(width)), cv2.LINE_AA, 4)
