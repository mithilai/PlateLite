# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

import random

import numpy as np
import pytest
import torch

from platelite.charset import IMG_H, IMG_W, MAX_LEN, NUM_CLASSES, STATES, decode_ids, encode
from platelite.decode import decode
from platelite.model import PlateNet
from platelite.synth import font_files, generate, random_plate


def probs_for(text, alternatives=()):
    """One-hot-ish probabilities; alternatives = (slot, char, probability)."""
    p = np.full((MAX_LEN, NUM_CLASSES), 1e-4)
    p[np.arange(MAX_LEN), encode(text)] = 0.95
    for slot, ch, prob in alternatives:
        p[slot, encode(ch)[0]] = prob
    return p / p.sum(1, keepdims=True)


def test_encode_roundtrip():
    assert decode_ids(encode("MH12AB1234")) == "MH12AB1234"


def test_generated_text_always_fits_and_encodes():
    rng = random.Random(1)
    for _ in range(5000):
        text = "".join(random_plate(rng))
        assert 4 <= len(text) <= MAX_LEN and decode_ids(encode(text)) == text


def test_generate_is_deterministic_and_well_formed():
    a, b = generate(7), generate(7)
    assert a[1] == b[1] and np.array_equal(a[0], b[0])
    assert a[0].shape == (IMG_H, IMG_W) and a[0].dtype == np.uint8


def test_heldout_fonts_do_not_leak_into_training():
    assert not {f for g in font_files("train") for f in g} & {f for g in font_files("test") for f in g}


def test_model_shape():
    assert PlateNet().eval()(torch.zeros(2, 1, IMG_H, IMG_W)).shape == (2, MAX_LEN, NUM_CLASSES)


@pytest.mark.parametrize("text,fmt", [
    ("MH12AB1234", "standard"), ("DL1CAB1234", "standard"), ("KA05M0007", "standard"),
    ("22BH1234AA", "bharat"), ("77CD12", "other"), ("ZZ99Q", "other"),
])
def test_clean_reads_survive_decoding(text, fmt):
    r = decode(probs_for(text))
    assert (r.text, r.format) == (text, fmt)


def test_lookalikes_fixed_by_position():
    # Letter O seen where a digit must be; 0 is a plausible second choice.
    r = decode(probs_for("MH12ABO234", [(6, "0", 0.3)]))
    assert r.text == "MH12AB0234" and r.raw_text == "MH12ABO234"


def test_confident_odd_plate_is_not_forced_into_format():
    assert decode(probs_for("MH12ABO234")).text == "MH12ABO234"


def test_every_state_code_decodes():
    for s in STATES:
        assert decode(probs_for(f"{s}12AB1234")).format == "standard"


def test_valid_short_number_is_not_padded_by_format_rules():
    # Slot 9 is a near coin-flip between "empty" and "6"; the raw read is legal.
    p = probs_for("WB19TC273")
    p[9] = 1e-4
    p[9, 0], p[9, encode("6")[0]] = 0.55, 0.44
    assert decode(p / p.sum(1, keepdims=True)).text == "WB19TC273"
