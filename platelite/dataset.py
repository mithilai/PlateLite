# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Pre-render synthetic crops to disk: python -m platelite.dataset --n 200000"""

import argparse
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np

from .charset import IMG_H, IMG_W, MAX_LEN, encode
from .log import setup_logging
from .synth import generate

logger = logging.getLogger(__name__)


def _init():
    cv2.setNumThreads(1)


def _chunk(job):
    path, split, start, count, offset, n = job
    images = np.lib.format.open_memmap(path / "images.npy", mode="r+")
    labels = np.lib.format.open_memmap(path / "labels.npy", mode="r+")
    metas = []
    for i in range(count):
        img, text, meta = generate(start + offset + i, split)
        images[offset + i] = img
        labels[offset + i] = encode(text)
        metas.append([int(meta["two_line"]), *[round(p, 1) for p in meta["pose"]], meta["src_w"]])
    images.flush()
    labels.flush()
    return offset, metas


def build(path: Path, split: str, n: int, seed: int = 0, workers: int = 12, chunk: int = 500):
    path.mkdir(parents=True, exist_ok=True)
    np.lib.format.open_memmap(path / "images.npy", "w+", np.uint8, (n, IMG_H, IMG_W)).flush()
    np.lib.format.open_memmap(path / "labels.npy", "w+", np.uint8, (n, MAX_LEN)).flush()
    meta = np.zeros((n, 5), np.float32)  # two_line, yaw, pitch, roll, source width
    jobs = [(path, split, seed, min(chunk, n - o), o, n) for o in range(0, n, chunk)]
    t, done = time.time(), 0
    with mp.Pool(workers, _init) as pool:
        for offset, m in pool.imap_unordered(_chunk, jobs):
            meta[offset : offset + len(m)] = m
            done += len(m)
            if done % 20000 < chunk:
                logger.info(f"{split}: {done}/{n}  {done / (time.time() - t):.0f} img/s")
    np.save(path / "meta.npy", meta)
    (path / "info.json").write_text(json.dumps({"split": split, "n": n, "seed": seed}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--n-test", type=int, default=6_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    setup_logging("dataset")
    build(a.out / "test", "test", a.n_test, 0, a.workers)
    build(a.out / "train", "train", a.n, a.seed, a.workers)
