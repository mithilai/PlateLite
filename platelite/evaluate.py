# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Accuracy on the synthetic test split or on a folder of real crops.

  python -m platelite.evaluate --ckpt runs/v0/best.pt
  python -m platelite.evaluate --ckpt runs/v0/best.pt --real real_test/

A real folder needs labels.csv with "filename,text" rows.
"""

import argparse
import csv
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from .charset import decode_ids
from .decode import decode
from .log import CONSOLE_ONLY, setup_logging
from .model import PlateNet
from .synth import preprocess

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict(net, images, batch=512):
    """uint8 N x H x W -> softmax probabilities N x MAX_LEN x NUM_CLASSES."""
    dev = next(net.parameters()).device
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.asarray(images[i : i + batch])).to(dev).float().div_(255).unsqueeze(1)
        out.append(net(x).softmax(-1).cpu().numpy())
    return np.concatenate(out)


def report(probs, labels):
    pred = probs.argmax(-1)
    return {"plate_acc": float((pred == labels).all(1).mean()), "slot_acc": float((pred == labels).mean())}


def slices(probs, labels, meta):
    truth = [decode_ids(r) for r in labels]
    reads = [decode(p) for p in probs]
    ok_raw = np.array([r.raw_text == t for r, t in zip(reads, truth)])
    ok = np.array([r.text == t for r, t in zip(reads, truth)])
    conf = np.array([r.confidence for r in reads])
    tilt = np.maximum(np.abs(meta[:, 1]), np.abs(meta[:, 2]))
    roll = np.abs(meta[:, 3])
    normal = roll <= 35
    groups = {
        "all": np.ones(len(ok), bool),
        "one line": meta[:, 0] == 0,
        "two line": meta[:, 0] == 1,
        "tilt 0-20 deg": normal & (tilt <= 20),
        "tilt 20-45 deg": normal & (tilt > 20) & (tilt <= 45),
        "tilt 45-65 deg": normal & (tilt > 45),
        "roll > 35 deg (sideways/upside down)": ~normal,
        "crop under 90 px wide": meta[:, 4] < 90,
        "crop over 90 px wide": meta[:, 4] >= 90,
    }
    logger.info(f"{'slice':38s} {'n':>6s} {'raw':>7s} {'decoded':>8s}")
    for k, m in groups.items():
        if m.any():
            logger.info(f"{k:38s} {m.sum():6d} {ok_raw[m].mean():7.2%} {ok[m].mean():8.2%}")
    logger.info("Reject low-confidence reads (accept only above threshold):")
    for th in (0.5, 0.7, 0.8, 0.9):
        m = conf >= th
        if m.any():
            logger.info(f"  conf >= {th}: answers {m.mean():.1%} of crops, {ok[m].mean():.2%} correct")


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def real(net, folder: Path):
    rows = [r for r in csv.reader(open(folder / "labels.csv", encoding="utf-8")) if r]
    images = np.stack([preprocess(cv2.imread(str(folder / f))) for f, _ in rows])
    hit = err = chars = 0
    for (f, truth), p in zip(rows, predict(net, images)):
        r = decode(p)
        d = edit_distance(r.text, truth)
        hit, err, chars = hit + (d == 0), err + d, chars + len(truth)
        logger.info(f"{'ok ' if d == 0 else 'BAD'} {truth:12s} -> {r.text:12s} raw {r.raw_text:12s} conf {r.confidence:.2f}  {f}", extra=CONSOLE_ONLY)
    logger.info(f"real crops: {hit}/{len(rows)} plates exact, character error rate {err / chars:.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/test"))
    ap.add_argument("--real", type=Path)
    a = ap.parse_args()
    setup_logging("evaluate")
    net = PlateNet().eval()
    net.load_state_dict(torch.load(a.ckpt, weights_only=True, map_location="cpu"))
    net = net.cuda() if torch.cuda.is_available() else net
    if a.real:
        real(net, a.real)
    else:
        lab = np.load(a.data / "labels.npy")
        slices(predict(net, np.load(a.data / "images.npy")), lab, np.load(a.data / "meta.npy"))
