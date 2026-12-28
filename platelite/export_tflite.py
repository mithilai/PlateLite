# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Export TFLite (LiteRT) models for Android: python -m platelite.export_tflite

Runs on Linux or macOS with `pip install litert-torch` (use WSL on Windows).

Model contract:  input   uint8   1 x 96 x 192 x 1 (grayscale plate crop, stretched, 0-255)
                 output  float32 1 x 12 x 37      (class 0 = empty slot)
"""

import argparse
import logging
import time
from pathlib import Path

import litert_torch
import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from torch import nn

from .charset import IMG_H, IMG_W
from .log import setup_logging
from .model import PlateNet

logger = logging.getLogger(__name__)


class Deployable(nn.Module):
    """Android-style NHWC uint8 input; scaling and softmax are inside the model."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image.reshape(1, 1, IMG_H, IMG_W).float() / 255.0).softmax(-1)


def quantize(src: Path, dst: Path):
    """8-bit weights with float activations: smaller, and close to full accuracy."""
    try:
        from litert_quantizer import quantizer, recipe
    except ImportError:
        from ai_edge_quantizer import quantizer, recipe
    q = quantizer.Quantizer(str(src))
    q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    q.quantize().export_model(str(dst), overwrite=True)


def stamp(path: Path):
    """Record authorship and licence in the model's description field."""
    import flatbuffers
    from ai_edge_litert import schema_py_generated as schema

    raw = path.read_bytes()
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    for buf in m.buffers:  # quantized files keep weights after the flatbuffer; move them inside
        if buf.offset and buf.offset > 1:
            buf.data = np.frombuffer(raw, np.uint8, buf.size, buf.offset)
            buf.offset = buf.size = 0
    m.description = "PlateLite. Copyright 2026 Mithil Maske. Apache-2.0"
    b = flatbuffers.Builder(1024)
    b.Finish(m.Pack(b), file_identifier=b"TFL3")
    path.write_bytes(bytes(b.Output()))


def run(path: Path, images):
    it = Interpreter(model_path=str(path), num_threads=2)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    logger.info("%s input %s %s, output %s %s", path.name, i["shape"].tolist(), i["dtype"].__name__, o["shape"].tolist(), o["dtype"].__name__)
    out, t = [], time.perf_counter()
    for im in images:
        it.set_tensor(i["index"], im[None, :, :, None])
        it.invoke()
        out.append(it.get_tensor(o["index"])[0].copy())
    return np.stack(out), (time.perf_counter() - t) / len(images) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("models/plate.pt"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--data", type=Path, help="dataset folder with test/images.npy and test/labels.npy")
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    setup_logging("export_tflite")

    net = PlateNet().eval()
    net.load_state_dict(torch.load(a.ckpt, weights_only=True, map_location="cpu"))
    model = Deployable(net).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    full, small = a.out / "plate_fp32.tflite", a.out / "plate_int8.tflite"
    litert_torch.convert(model, (torch.zeros(1, IMG_H, IMG_W, 1, dtype=torch.uint8),)).export(str(full))
    quantize(full, small)
    for p in (full, small):
        stamp(p)

    if a.data:
        images = np.load(a.data / "test/images.npy")[: a.n]
        labels = np.load(a.data / "test/labels.npy")[: a.n]
    else:
        images, labels = np.random.default_rng(0).integers(0, 256, (20, IMG_H, IMG_W), dtype=np.uint8), None
    with torch.no_grad():
        ref = np.concatenate([model(torch.from_numpy(im[None, :, :, None].copy())).numpy() for im in images])
    for p in (full, small):
        out, ms = run(p, images)
        acc = "" if labels is None else f"  plate acc {(out.argmax(-1) == labels).all(1).mean():.4f} (PyTorch {(ref.argmax(-1) == labels).all(1).mean():.4f})"
        logger.info("%s: %.2f MB%s  %.1f ms (2 PC threads)  max prob diff vs PyTorch %.4f", p.name, p.stat().st_size / 1e6, acc, ms, np.abs(out - ref).max())


if __name__ == "__main__":
    main()
