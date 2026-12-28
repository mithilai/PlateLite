# PlateLite

![A yellow license plate assembles from code and is read by a phone. Title: I built a license plate reader with zero real training photos](docs/cover.jpg)

**Offline license plate OCR for phones and edge devices.** PlateLite reads the number from a
cropped photo of an Indian number plate. The model is 8 MB, or 2.7 MB compressed, and was
trained without a single real photo. Files for ONNX Runtime, Android (TFLite) and Apple (Core ML) are
included, and so is everything used to make it.

Created by **Mithil Maske**. Free for commercial use; [please give credit](#licence-and-credit).

[Model on Hugging Face](https://huggingface.co/Mithil-AI/platelite) · [Technical report](https://doi.org/10.5281/zenodo.25728819) ([PDF](paper/platelite.pdf)) · [Article](https://medium.com/@mithilmaske/i-built-a-license-plate-reader-with-zero-real-training-photos-202eac212386)

- One-line and two-line plates
- Photos from the front or slightly from the side
- State series (`MH12AB1234`), BH series, commercial, EV, temporary, military and vintage formats
- White, yellow, black, green, red and blue plates, including hand-painted block letters
- Trained only on synthetic plates drawn by code, with no pretrained weights

![Fifteen generated plates in six colours, each above the grey image the model receives](docs/generated.png)

> **First release.** It reads about 3 in 4 real plates completely correctly. Do not use it on
> its own for fines, access control or any decision where a wrong number causes harm.

## Quick start

Needs Python 3.11 or newer.

```
git clone https://github.com/mithilai/PlateLite.git
cd PlateLite
pip install -r requirements.txt
python -m platelite.read examples/plate_1.png
```

From Python:

```python
import cv2
from platelite.read import PlateReader

reader = PlateReader()
result = reader.read(cv2.imread("examples/plate_1.png"))
print(result.text, result.confidence)
```

Give it an image containing just the plate. It does not find plates in a full vehicle photo;
use a plate detector first, such as
[YOLOv8-License-Plate](https://github.com/mithilai/YOLOv8-License-Plate).

**A little space around the plate is fine.** Accuracy holds up to about 30% extra space on each side,
then falls. On 106 real plates:

| Extra space on each side | Fully correct |
|---|---|
| None | 80 (75%) |
| 10% | 84 (79%) |
| 20% | 79 (75%) |
| 30% | 82 (77%) |
| 50% | 65 (61%) |
| 75% | 42 (40%) |

## Accuracy

Measured on 106 real Indian plates that played no part in training or designing the model: 62 from openly licensed web
photos and 44 from phone photos. The rules and labels were written down before any model was run.
A plate counts only if every character is right.

| Plates, closely cropped | Fully correct |
|---|---|
| **All** | **80 of 106 (75%)** |
| One line | 51 of 66 (77%) |
| Two lines | 29 of 40 (73%) |
| White | 34 of 43 (79%) |
| Yellow | 41 of 55 (75%) |

There were only three black plates (two read correctly), three green (all correct), one red and one
military (both misread), and no blue, so those are barely tested.

`confidence` helps you decide when to ask for another photo. At 0.9 or higher, the model answered
70 of the 106 plates and got 3 wrong. The compressed ONNX file read 78 of the 106.

### Compared with other open readers

![Bar chart of plates read correctly out of 106: PlateLite 80, RapidOCR 64, fast-plate-ocr XS 39, fast-plate-ocr S 24, EasyOCR 17](docs/comparison.png)

Same 106 plates, no reader fine-tuned. The letter O and the digit 0 count as equal for everyone.

| Reader | Close crop | 30% extra space | Model size | Time per plate |
|---|---|---|---|---|
| **PlateLite** | **80** | **82** | 8.1 MB | 18 ms |
| RapidOCR (PP-OCRv6 small) | 64 | 63 | 31.7 MB | 439 ms |
| fast-plate-ocr XS v2 | 39 | 14 | 3.3 MB | 3 ms |
| fast-plate-ocr S v2 | 24 | 17 | 5.3 MB | 24 ms |
| EasyOCR | 17 | 15 | 98.3 MB | not timed |

Times are for two threads on a laptop processor. The comparison favours PlateLite, which was built for
Indian plates; the others are general readers or cover many countries.

This is a small test set, so expect your results to differ: the 95% interval is 67–83%. Plates that
could not be read by eye were left out, the labels were written with an AI tool and then all checked by the author, and the same test was used to choose
this model over an earlier candidate.

**Known weak spots:** strongly slanted or decorative lettering, extra text and logos on the plate,
look-alikes such as B/8, and small or blurred two-line plates. Red trade plates and military plates are
barely tested. Temporary plates (`T1026MH1234`) have been tried on only one example image.

**Not supported:** curvy lettering, regional scripts, and sideways or upside-down photos.

## Using the model in a mobile app

| File in `models/` | Use it with | Size | Input |
|---|---|---|---|
| `plate_fp32.onnx` | [ONNX Runtime](https://onnxruntime.ai), any platform | 8.1 MB | `uint8`, 1 × 1 × 96 × 192 |
| `plate_int8.onnx` | ONNX Runtime, compressed | 2.7 MB | `uint8`, 1 × 1 × 96 × 192 |
| `plate_fp32.tflite` | [LiteRT / TFLite](https://ai.google.dev/edge/litert), Android | 8.1 MB | `uint8`, 1 × 96 × 192 × 1 |
| `plate_int8.tflite` | LiteRT / TFLite, compressed | 2.6 MB | `uint8`, 1 × 96 × 192 × 1 |
| `PlateLite.mlpackage` | Core ML, iOS 15 or newer | 4.1 MB | 192 × 96 grayscale image |

For every file, convert the crop to grayscale and stretch it to 192 wide by 96 high, with values
0–255. The output is `float32`, 1 × 12 × 37: up to 12 characters, where class 0 is empty, then
`0-9`, `A-Z`.

The ONNX and TFLite files were checked against the original model on a PC. **The Core ML file has
been converted but not yet run on an Apple device**, so test it before relying on it. There is no
ready-made mobile SDK yet, and speed on real phones has not been measured.

Take the highest class in each of the 12 positions and skip the empty ones. To also get the
Indian format rules and the confidence score, port `platelite/decode.py`, which is short.

## How it was made

There was no plate dataset to start from, and the public ones we looked at had unclear or
non-commercial terms. So every training image is drawn by code. Nothing here is hidden: the generator, the
network, the training script and the weights are all in this repository.

### 1. Draw the training images

![Six steps from a random number to a grey, blurred plate photo, shown for three plates](docs/how_images_are_made.png)

A program picks a random number in a real Indian format, draws the plate, damages it, turns it in 3D and then
spoils the picture the way a phone camera would. Because the program chose the number, every label is
exactly right. The plates at the top of this page were all made this way.

All of these numbers are random. The code is in [`platelite/synth.py`](platelite/synth.py), and the hand-painted
lettering is in [`platelite/painted.py`](platelite/painted.py).

### 2. A small network that reads all characters at once

![Network diagram: convolution blocks, transformer encoder, twelve slot queries, format-aware decoder](docs/architecture.png)

It does not detect characters one by one, as an R-CNN would, or read strictly left to right, as a CRNN
would. Twelve learned queries, one per character position, each look over the whole plate and return a
digit, a letter or nothing. That is why one-line and two-line plates need no separate handling. The
network has 2.0 million parameters and is in [`platelite/model.py`](platelite/model.py).

This generated plate shows where each slot looks:

![Ten copies of a two-line plate, each with a different character highlighted in reading order](docs/attention.png)

### 3. Learn from real mistakes, without training on real photos

![Development loop: draw images, train, test on real photos, study errors, improve the drawing code](docs/development.png)

The lesson that mattered most: **test on real plates early, then fix the data.** Correct plates out of the
106 in the final test, for each stage of development:

![Line chart of plates read correctly at each stage, rising from 58 to 80 for close crops and from 22 to 82 for loose crops](docs/stages.png)

| Stage | What changed | Close crop | 30% extra space |
|---|---|---|---|
| 1 | First generator | 58 | 22 |
| 2 | Line breaks inside the letters (`DL5SA` / `B2047`), serif fonts, logos | 72 | 36 |
| 3 | Looser crops with some vehicle around the plate | 70 | 63 |
| 4 | Temporary plates, lines of unequal height | 70 | 70 |
| **Release** | Hand-painted lettering, frames, extra words, and a wider network | **80** | **82** |

The scores on generated test images did not show any of these gaps. Only real photos did.

The full story, with the failures, is in the [technical report](https://doi.org/10.5281/zenodo.25728819). If you want to
build something like this with no data, start with `platelite/synth.py` and change it to match your own plates.

## Train it yourself

Needs an NVIDIA GPU with 8 GB of memory. On an RTX 5050 laptop, one pass over 200,000 images takes about
five and a half minutes, so the 14 passes below take about an hour and a quarter. This continues from the released
weights; leave out `--init` to start from nothing, and expect to need more passes.

```
pip install -r requirements-train.txt
python -m platelite.dataset --out data/mine --n 200000
python -m platelite.train --data data/mine --out runs/mine --init models/plate.pt --epochs 14 --lr 0.0012
python -m platelite.evaluate --ckpt runs/mine/best.pt --data data/mine/test
python -m platelite.export --ckpt runs/mine/best.pt --data data/mine
```

To test on your own photos, put crops and a `labels.csv` with `filename,text` rows in a folder and
add `--real that_folder` to the evaluate command.

## Contributing

Reports of plates it reads wrongly are the most useful contribution. Plate numbers can identify
people, so share only photos you have permission to publish.

## Licence and credit

[Apache License 2.0](LICENSE). You can use this in commercial and closed-source products, and
**you do not have to publish your own code**.

If you redistribute the code or the model, including inside an app, you must include the licence
and keep the copyright notices and the [NOTICE](NOTICE) file.

Please also credit the project where people can see it, such as an About page, README or paper:

> Plate reading by [PlateLite](https://github.com/mithilai/PlateLite), created by Mithil Maske

In a paper, please cite the technical report:

```bibtex
@techreport{maske2026platelite,
  author      = {Maske, Mithil},
  title       = {{PlateLite}: Reading {Indian} Licence Plates on Edge Devices with No Real Training Images},
  institution = {Zenodo},
  year        = {2026},
  doi         = {10.5281/zenodo.25728819}
}
```

Fonts and other components keep their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
