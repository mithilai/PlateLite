# Third-party components

PlateLite includes fonts used to draw synthetic plates. Each family in
`assets/fonts/` keeps its own licence file next to the font: SIL Open Font License 1.1
for most, Apache License 2.0 for Permanent Marker, Roboto Slab and Ultra.

The code depends on these packages, which are installed separately and not included here:

| Package | Licence |
|---|---|
| NumPy | BSD-3-Clause |
| OpenCV | Apache-2.0 |
| Pillow | MIT-CMU |
| ONNX Runtime | MIT |
| PyTorch (training) | BSD-3-Clause |
| ONNX (export) | Apache-2.0 |
| ONNX Script (export) | MIT |
| Core ML Tools (Apple export) | BSD-3-Clause |
| LiteRT Torch (Android export) | Apache-2.0 |
| pytest (tests) | MIT |

If you ship an app containing any of these, include their licence texts as they require.
