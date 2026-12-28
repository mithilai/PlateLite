# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Character set, label encoding and Indian registration-number vocabulary."""

import numpy as np

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PAD = 0  # class 0 means "no character in this slot"
NUM_CLASSES = len(CHARS) + 1
MAX_LEN = 12

IMG_H, IMG_W = 96, 192

STATES = (
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP "
    "MZ NL OD OR PB PY RJ SK TN TR TS TG UK UA UP WB"
).split()


def encode(text: str) -> np.ndarray:
    if len(text) > MAX_LEN:
        raise ValueError(f"plate text longer than {MAX_LEN}: {text!r}")
    out = np.zeros(MAX_LEN, dtype=np.uint8)
    for i, c in enumerate(text):
        out[i] = CHARS.index(c) + 1
    return out


def decode_ids(ids) -> str:
    return "".join(CHARS[i - 1] for i in ids if i != PAD)
