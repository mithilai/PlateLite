# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Export to ONNX (float + int8) and verify both: python -m platelite.export

Model contract:  input  "image"  uint8   1 x 1 x 96 x 192  (grayscale crop, stretched)
                 output "probs"  float32 1 x 12 x 37       (class 0 = empty slot)
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn

from .charset import IMG_H, IMG_W
from .evaluate import report
from .log import setup_logging
from .model import PlateNet

logger = logging.getLogger(__name__)


class Deployable(nn.Module):
    """Bakes scaling and softmax into the graph so apps cannot get them wrong."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image.float() / 255.0).softmax(-1)


def stamp(path):
    """Record authorship and licence, and drop exporter notes that contain local file paths."""
    m = onnx.load(str(path))
    for item in (m.graph, *m.graph.node, *m.graph.value_info, *m.graph.initializer, *m.graph.input, *m.graph.output):
        item.ClearField("metadata_props")
        item.ClearField("doc_string")
    onnx.helper.set_model_props(m, {"name": "PlateLite", "author": "Mithil Maske", "copyright": "Copyright 2026 Mithil Maske", "license": "Apache-2.0"})
    onnx.save(m, str(path))


class Calibration(CalibrationDataReader):
    def __init__(self, images):
        self.it = iter(images)

    def get_next(self):
        im = next(self.it, None)
        return None if im is None else {"image": im[None, None]}


def run(path, images, threads=2):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    s.run(None, {"image": images[0][None, None]})
    t = time.perf_counter()
    out = np.concatenate([s.run(None, {"image": im[None, None]})[0] for im in images])
    return out, (time.perf_counter() - t) / len(images) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("runs/v0/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--n", type=int, default=1500)
    a = ap.parse_args()
    setup_logging("export")

    net = PlateNet().eval()
    net.load_state_dict(torch.load(a.ckpt, weights_only=True, map_location="cpu"))
    model = Deployable(net).eval()
    fp, prep, q8 = (a.ckpt.parent / n for n in ("plate_fp32.onnx", "plate_prep.onnx", "plate_int8.onnx"))
    dummy = torch.zeros(1, 1, IMG_H, IMG_W, dtype=torch.uint8)
    torch.onnx.export(model, (dummy,), str(fp), input_names=["image"], output_names=["probs"], opset_version=18, dynamo=True, external_data=False, verbose=False)

    calib = np.load(a.data / "train/images.npy", mmap_mode="r")[:400]
    quant_pre_process(str(fp), str(prep))
    quantize_static(
        str(prep), str(q8), Calibration([np.asarray(c) for c in calib]), quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"], per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
    )

    for p in (fp, q8):
        stamp(p)

    images = np.load(a.data / "test/images.npy")[: a.n]
    labels = np.load(a.data / "test/labels.npy")[: a.n]
    with torch.no_grad():
        ref = np.concatenate([model(torch.from_numpy(im[None, None])).numpy() for im in images[:200]])
    for name, p in (("fp32", fp), ("int8", q8)):
        out, ms = run(p, images)
        drift = np.abs(out[:200] - ref).max()
        logger.info(f"{name}: {p.stat().st_size / 1e6:.2f} MB  plate acc {report(out, labels)['plate_acc']:.4f}  {ms:.1f} ms (2 PC threads)  max prob diff vs torch {drift:.4f}")


if __name__ == "__main__":
    main()
