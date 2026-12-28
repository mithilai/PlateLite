# Copyright 2026 Mithil Maske
# SPDX-License-Identifier: Apache-2.0

"""Read plate crops with the exported model: python -m platelite.read crop1.jpg crop2.jpg"""

import logging
import sys
from pathlib import Path

import cv2
import onnxruntime as ort

from .decode import Reading, decode
from .log import CONSOLE_ONLY, setup_logging
from .synth import preprocess

logger = logging.getLogger(__name__)

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models/plate_fp32.onnx"


class PlateReader:
    def __init__(self, model=DEFAULT_MODEL):
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def read(self, crop) -> Reading:
        """crop: grayscale or BGR uint8 array containing one plate."""
        return decode(self.session.run(None, {"image": preprocess(crop)[None, None]})[0][0])


if __name__ == "__main__":
    setup_logging("read")
    reader = PlateReader()
    for path in sys.argv[1:]:
        image = cv2.imread(path)
        if image is None:
            logger.warning(f"{path}: cannot read image")
            continue
        r = reader.read(image)
        logger.info(f"{path}: {r.text}  confidence {r.confidence:.2f}  format {r.format}", extra=CONSOLE_ONLY)
    logger.info("processed %d image(s)", len(sys.argv) - 1)
