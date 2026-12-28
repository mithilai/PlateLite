# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Export a Core ML package for Apple devices: python -m platelite.export_coreml

Runs on Linux or macOS (Apple does not support the converter on Windows; use WSL).
On macOS it also checks the converted model against PyTorch.

Model contract:  input  "image"  96 x 192 grayscale image (plate crop, stretched)
                 output "probs"  1 x 12 x 37 (class 0 = empty slot)
"""

import argparse
import logging
import platform
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from PIL import Image
from torch import nn

from .charset import IMG_H, IMG_W
from .log import setup_logging
from .model import PlateNet

logger = logging.getLogger(__name__)


class Deployable(nn.Module):
    """Core ML scales the image to 0-1; this adds the softmax."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image).softmax(-1)


def convert(ckpt: Path, out: Path):
    net = PlateNet().eval()
    net.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"))
    model = Deployable(net).eval()
    traced = torch.jit.trace(model, torch.rand(1, 1, IMG_H, IMG_W))
    ml = ct.convert(
        traced,
        inputs=[ct.ImageType("image", shape=(1, 1, IMG_H, IMG_W), scale=1 / 255.0, color_layout=ct.colorlayout.GRAYSCALE)],
        outputs=[ct.TensorType("probs")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        compute_precision=ct.precision.FLOAT16,
    )
    ml.author = "Mithil Maske"
    ml.license = "Apache-2.0. Copyright 2026 Mithil Maske"
    ml.short_description = "PlateLite: reads Indian licence plates from a cropped plate image."
    ml.version = "1.0.0"
    ml.input_description["image"] = "Grayscale plate crop stretched to 192 wide x 96 high"
    ml.output_description["probs"] = "12 character slots x 37 classes: 0 = empty, then 0-9, A-Z"
    ml.save(str(out))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    logger.info("saved %s (%.2f MB)", out, size)
    return ml, model


def verify(ml, model, n=20):
    """Compare against PyTorch. Core ML can only run models on macOS."""
    if platform.system() != "Darwin":
        logger.warning("not on macOS: the package was converted but could not be run here")
        return
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(n):
        im = rng.integers(0, 256, (IMG_H, IMG_W), dtype=np.uint8)
        got = ml.predict({"image": Image.fromarray(im)})["probs"]
        with torch.no_grad():
            want = model(torch.from_numpy(im)[None, None].float() / 255).numpy()
        worst = max(worst, float(np.abs(got - want).max()))
    logger.info("largest probability difference vs PyTorch: %.4f", worst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("models/plate.pt"))
    ap.add_argument("--out", type=Path, default=Path("models/PlateLite.mlpackage"))
    a = ap.parse_args()
    setup_logging("export_coreml")
    logging.getLogger("coremltools").setLevel(logging.WARNING)  # one line per graph edit otherwise
    verify(*convert(a.ckpt, a.out))
