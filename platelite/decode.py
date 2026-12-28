# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Turn per-slot probabilities into a plate string.

The network's own reading is always returned. A format-aware reading is
preferred only when it is nearly as likely, so look-alikes (0/O, 1/I, 8/B, 5/S)
are resolved by position without forcing odd plates into an Indian pattern.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

import numpy as np

from .charset import CHARS, MAX_LEN, STATES, decode_ids

_DIG = np.array([CHARS.index(c) + 1 for c in "0123456789"])
_LET = np.array([CHARS.index(c) + 1 for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"])
_ST = np.array([[CHARS.index(a) + 1, CHARS.index(b) + 1] for a, b in STATES])
_BH = [CHARS.index("B") + 1, CHARS.index("H") + 1]

# Everything after the state code: RTO digits, series letters, number.
_STANDARD = [
    "D" * r + "L" * s + "D" * n
    for r, s, n in itertools.product((1, 2), (0, 1, 2, 3), (1, 2, 3, 4))
    if s or r + n >= 5  # without a series, only accept the full old format
]

# Log-score costs for readings that are legal but unusual on Indian plates.
_COST_IO_IN_SERIES = 2.5  # I and O are not normally issued in series letters
_COST_SHORT_NUMBER = 1.5  # numbers are nearly always zero-padded to 4 digits
_IO = {CHARS.index("I") + 1, CHARS.index("O") + 1}

# Raw readings that already look right are never rewritten.
_VALID = {
    "standard": re.compile(rf"(?:{'|'.join(STATES)})(?:\d{{1,2}}[A-HJ-NP-Z]{{1,3}}\d{{1,4}}|\d{{5,6}})"),
    "bharat": re.compile(r"\d\dBH\d{4}[A-HJ-NP-Z]{1,2}"),
}


@dataclass
class Reading:
    text: str
    confidence: float  # probability-like score of the least certain character
    format: str  # "standard", "bharat" or "other"
    raw_text: str  # unconstrained network output


def decode(probs: np.ndarray, max_penalty: float = 5.0) -> Reading:
    """probs: MAX_LEN x NUM_CLASSES softmax output for one image."""
    lp = np.log(np.clip(probs, 1e-9, 1))
    raw_ids = lp.argmax(1)
    raw_score = lp.max(1).sum()
    raw_text = decode_ids(raw_ids)
    for name, pattern in _VALID.items():
        if pattern.fullmatch(raw_text):
            return Reading(raw_text, float(probs.max(1).min()), name, raw_text)

    pad_tail = np.append(np.cumsum(lp[::-1, 0])[::-1], 0.0)  # score of padding from i on

    dig, let = _DIG[lp[:, _DIG].argmax(1)], _LET[lp[:, _LET].argmax(1)]
    best = (-np.inf, None, "other")

    st = _ST[(lp[0, _ST[:, 0]] + lp[1, _ST[:, 1]]).argmax()]
    for pat in _STANDARD:
        ids = list(st) + [dig[i + 2] if c == "D" else let[i + 2] for i, c in enumerate(pat)]
        cost = _COST_IO_IN_SERIES * sum(c == "L" and ids[i + 2] in _IO for i, c in enumerate(pat))
        cost += _COST_SHORT_NUMBER * (not pat.endswith("DDDD"))
        best = max(best, (_score(lp, ids, pad_tail) - cost, ids, "standard"), key=lambda t: t[0])
    for n in (1, 2):
        ids = [dig[0], dig[1], *_BH, *dig[4:8], *let[8 : 8 + n]]
        best = max(best, (_score(lp, ids, pad_tail), ids, "bharat"), key=lambda t: t[0])

    score, ids, fmt = best
    if raw_score - score > max_penalty:
        ids, fmt = [i for i in raw_ids], "other"
    full = list(ids) + [0] * (MAX_LEN - len(ids))
    conf = float(min(probs[i, c] for i, c in enumerate(full)))
    return Reading(decode_ids(ids), conf, fmt, raw_text)


def _score(lp, ids, pad_tail):
    return sum(lp[i, c] for i, c in enumerate(ids)) + pad_tail[len(ids)]
