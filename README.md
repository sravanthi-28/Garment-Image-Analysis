# Garment Image Analysis & Preprocessing

Cognirex Solutions – AI/ML Intern Mini Assignment 02.

A Streamlit app that validates and preprocesses garment images, estimates the garment's location with a
bounding box, estimates foreground/background proportions, and reports image statistics, all with traditional
OpenCV / NumPy techniques (no deep learning).

> **Important:** this is a learning exercise. Garment location and the foreground/background split are
> **heuristic estimates**, not semantic segmentation, and are not guaranteed to be correct.

**Repository:** https://github.com/sravanthi-28/Garment-Image-Analysis

**Demo video:** https://drive.google.com/file/d/1Ol3OWgCHFn6rgGxdwZfm_wTcb8NCebAw/view?usp=sharing

## Features
| Requirement | Where |
|---|---|
| Upload JPG / JPEG / PNG | `app.py` (multi-file uploader) |
| Validation (type, dimensions, corrupted files) | `src/validation.py` |
| Resize with aspect ratio, normalization, colour-space conversion | `src/preprocessing.py` |
| Garment localization + bounding box | `src/localization.py`, `src/visualization.py` |
| Foreground/background estimate (documented heuristic) | `src/localization.py`, `src/analysis.py` |
| Dimensions, format, file size, brightness, bbox, fg/bg %, time | `src/pipeline.py` (report) |
| Original vs processed side by side | `app.py`, `src/visualization.py` |
| Batch testing, comparison images and CSV | `scripts/batch_test.py` |

## Project structure
```
garment_analysis/
├── app.py                  # Streamlit UI
├── src/
│   ├── validation.py       # file checks + safe loading
│   ├── preprocessing.py    # resize, normalize, colour spaces
│   ├── localization.py     # mask, contour, bounding box
│   ├── analysis.py         # brightness, fg/bg %, bbox scaling
│   ├── visualization.py    # overlays, boxes, matplotlib comparison
│   └── pipeline.py         # glue: one call runs everything
├── scripts/batch_test.py   # run a folder of images, save comparisons + CSV
├── tests/test_pipeline.py  # synthetic-image tests
├── samples/                # 12 test images (own photos)
│   ├── synthetic_demo/     # generated images for smoke tests only
│   └── invalid/            # deliberately broken file for the error-handling test
├── results/                # generated comparisons + results.csv
├── requirements.txt
└── requirements-dev.txt    # test dependencies (pytest)
```

## Setup
Developed and tested with Python 3.14 on Windows.

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```
Open the URL shown (usually http://localhost:8501), upload one or more images, and use the sidebar to switch method or
adjust sensitivity. The sensitivity slider only affects the colour-distance method; GrabCut does not use it.

### Batch testing
```bash
python scripts/batch_test.py --input samples --output results
python scripts/batch_test.py --input samples --output results_grabcut --method grabcut
```
This writes `*_comparison.png` (original vs processed) for each image and `results.csv`.

### Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
All 9 tests pass.

## How it works
1. **Validation** – extension must be jpg/jpeg/png; Pillow must open and verify the file (catches corrupted/truncated
   files); the real format must be JPEG/PNG (catches renamed files); sides must be 100–8000 px; file ≤ 20 MB.
   EXIF rotation is applied; transparent PNGs are flattened onto white.
2. **Preprocessing** – resize so the longest side is 512 px (default) with the *same* scale on both axes (aspect ratio
   preserved, never upscales); min-max normalize to float32 [0, 1] (and a z-score demo); convert to gray, RGB, HSV, LAB;
   a light Gaussian blur reduces noise before analysis.
3. **Localization (default: colour distance)**
   - Take the median LAB colour of a thin border strip as the *background colour*.
   - Compute each pixel's LAB distance to that colour.
   - Threshold with Otsu's method, floored at a minimum colour difference (sidebar slider).
   - Clean the mask with morphological close + open (kernel scales with image size).
   - Keep the largest outer contour plus other regions ≥ 10 % of its area (e.g. detached sleeves), fill them, then
     carve interior holes larger than 0.5 % of the image back out as background (e.g. the gap between an arm and
     the torso). The bounding box is `cv2.boundingRect` of the kept regions.
   - *Alternative:* **GrabCut** initialised with a rectangle inset 5 % from the border. If GrabCut fails on an
     image, the app falls back to the colour-distance method and shows a warning.
4. **Foreground/background estimate** – `foreground % = mask pixels / all pixels × 100`; background is the remainder.
   Computed on the resized working image. Labelled in the UI as an estimate.
5. **Report** – dimensions, format, file size, mean brightness (mean of grayscale, 0–255), bounding box in original and
   working-image coordinates (the original-image box is clamped to the image bounds), fg/bg %, method, processing time
   (preprocess → localize → analyse → render), and warnings.

## Assumptions
- The garment is the dominant object, roughly centred, on a fairly plain and evenly lit background.
- The image border is mostly background.
- One garment (or one outfit/set) per image.

## Limitations and known failure cases
- **Cluttered or textured backgrounds** – background objects are treated as foreground; a warning is shown when the
  border colour varies a lot.
- **Garment fills the frame** – if the garment touches most image edges, the border is not background, so the box
  becomes close to the whole image (seen in image_03, image_05 and image_12).
- **Shadows** – cast shadows differ in colour from the background and can be included in the box.
- **Garment colour similar to background** (e.g. white top on a white table) – part or all of the garment is missed
  and the box can land on the wrong region; a low-contrast warning may be shown (image_09).
- **Overlapping objects / people / hangers** – overlapping garments are merged into one region (image_07 and image_08);
  models, hands, hangers and props may also be included in the mask.
- **Gradients and vignetting** – uneven backgrounds break the single-background-colour assumption.
- **Morphology** smooths fine detail: gaps smaller than about 0.5 % of the image area are filled in, while larger
  enclosed gaps are kept as background.
- **Sensitivity slider** only applies to the colour-distance method, not GrabCut.
- The mask is binary and approximate; it is not suitable for production try-on or precise cut-outs.
- Not semantic segmentation: the code does not know what a garment is, only what differs from the border colour.

The next step (AI-based garment segmentation) is intended to replace the localization module; `pipeline.py` and the
rest are written to be reused.

## Test images and results
All 12 images in `samples/` (`image_01.jpeg` to `image_12.jpeg`) are **my own photos** (taken with a phone, no people or personal data), so there are no licensing restrictions. Results are from the default colour-distance method. The full per-image output is in [`results/results.csv`](results/results.csv), and each image has an original-vs-processed picture in [`results/`](results/). The error-handling test is shown at the end of this section. `samples/synthetic_demo/` holds a few generated images used only for quick smoke tests; they are not part of the 12 test photos.

### Summary of results

| # | File | Garment type | Background | Result | Notes |
|---|------|--------------|------------|--------|-------|
| 1 | `image_01` | T-shirt (dark green) | White table | Good | High contrast; box matches the shirt. |
| 2 | `image_02` | Striped ribbed top | Black cloth | Good | Light garment on dark background; striped texture is handled. |
| 3 | `image_03` | T-shirt (beige) | Dark cloth | Partial | Shirt touches the image edges, so the box is almost the whole image. |
| 4 | `image_04` | Jeans (cream) | Textured floor | Good | Box covers the jeans; floor texture is mostly ignored. |
| 5 | `image_05` | Printed top | Floor | Fail (expected) | Garment fills the frame, so no background border is available. |
| 6 | `image_06` | Hoodie (navy, hanging) | Wall | Partial | Box spans the hoodie width, but the garment is cropped at the edges and hangs off the frame. |
| 7 | `image_07` | Two garments tangled | Table | Fail | Both garments merge into one region covering the whole image. |
| 8 | `image_08` | Two garments overlapping | Table | Fail | Overlapping garments cannot be separated; foreground is very high. |
| 9 | `image_09` | Top (white ribbed) | White table | Fail | Garment colour is close to the background; foreground is tiny and the box lands on the wrong region. |
| 10 | `image_10` | Jeans (dark grey) | Tiled floor | Good | Strong colour contrast; floor texture triggers the non-uniform background warning. |
| 11 | `image_11` | Embroidered garment (cream, folded) | Dark floor | Good | Good contrast; folds make the outline irregular. |
| 12 | `image_12` | Kurta (pink) | Dark floor | Partial | Garment fills most of the frame, so the box is close to the full image. |

Summary: the method works well when there is a plain background and a visible border around the garment (image_01, image_02, image_04, image_10, image_11). It fails or degrades when the garment fills the frame, overlaps another garment, or matches the background colour.

### Measured output (default method)

| File | Size (px) | Mean brightness | Estimated bbox (x, y, w, h) | Foreground % | Background % | Time (ms) | Warnings (count) |
|---|---|---|---|---|---|---|---|
| `image_01` | 1600x1200 | 86.85 | (194, 0, 1344, 1153) | 67.52 | 32.48 | 32.97 | 1 |
| `image_02` | 1600x1200 | 82.24 | (78, 72, 1341, 1128) | 68.17 | 31.83 | 34.70 | 0 |
| `image_03` | 1600x1200 | 103.75 | (16, 0, 1516, 1200) | 72.48 | 27.52 | 39.35 | 0 |
| `image_04` | 1600x1200 | 79.15 | (28, 206, 1500, 681) | 33.99 | 66.01 | 32.35 | 0 |
| `image_05` | 1200x1600 | 135.10 | (0, 0, 1200, 1578) | 69.99 | 30.01 | 32.60 | 2 |
| `image_06` | 1200x1600 | 108.03 | (0, 0, 888, 1600) | 50.15 | 49.85 | 31.98 | 2 |
| `image_07` | 1600x1200 | 121.15 | (0, 0, 1600, 1200) | 70.37 | 29.63 | 35.58 | 2 |
| `image_08` | 1600x1200 | 125.91 | (0, 0, 1600, 1200) | 88.70 | 11.30 | 34.66 | 2 |
| `image_09` | 1200x1600 | 130.03 | (0, 522, 1200, 878) | 7.15 | 92.85 | 23.03 | 1 |
| `image_10` | 1600x1200 | 129.31 | (0, 194, 1600, 716) | 46.24 | 53.76 | 35.34 | 1 |
| `image_11` | 1600x1200 | 122.08 | (0, 159, 1509, 891) | 60.61 | 39.39 | 36.90 | 0 |
| `image_12` | 1600x1200 | 124.24 | (0, 0, 1447, 1200) | 63.09 | 36.91 | 31.40 | 2 |

Foreground/background percentages are **heuristic estimates** (mask pixels / all pixels), not semantic segmentation. Brightness is the mean grayscale value (0-255). Bounding boxes are in original-image pixels. Time covers preprocessing, localization, analysis and rendering. Times vary by run and machine.

### Original vs processed comparisons

Left: original image. Right: estimated garment mask (red tint) and bounding box (green).

**image_01** – T-shirt (dark green), white table: Good

<img src="results/image_01_comparison.png" width="700" alt="image_01 comparison">

**image_02** – Striped ribbed top, black cloth: Good

<img src="results/image_02_comparison.png" width="700" alt="image_02 comparison">

**image_03** – T-shirt (beige), dark cloth: Partial

<img src="results/image_03_comparison.png" width="700" alt="image_03 comparison">

**image_04** – Jeans (cream), textured floor: Good

<img src="results/image_04_comparison.png" width="700" alt="image_04 comparison">

**image_05** – Printed top, floor: Fail (expected)

<img src="results/image_05_comparison.png" width="700" alt="image_05 comparison">

**image_06** – Hoodie (navy, hanging), wall: Partial

<img src="results/image_06_comparison.png" width="700" alt="image_06 comparison">

**image_07** – Two garments tangled, table: Fail

<img src="results/image_07_comparison.png" width="700" alt="image_07 comparison">

**image_08** – Two garments overlapping, table: Fail

<img src="results/image_08_comparison.png" width="700" alt="image_08 comparison">

**image_09** – Top (white ribbed), white table: Fail

<img src="results/image_09_comparison.png" width="700" alt="image_09 comparison">

**image_10** – Jeans (dark grey), tiled floor: Good

<img src="results/image_10_comparison.png" width="700" alt="image_10 comparison">

**image_11** – Embroidered garment (cream, folded), dark floor: Good

<img src="results/image_11_comparison.png" width="700" alt="image_11 comparison">

**image_12** – Kurta (pink), dark floor: Partial

<img src="results/image_12_comparison.png" width="700" alt="image_12 comparison">

### Error handling test

Invalid files are rejected by `src/validation.py` with a clear message, and the app keeps running and processes any
other valid images uploaded at the same time.

| Test file | What it is | Expected behaviour | Result |
|---|---|---|---|
| `samples/invalid/fake.jpg` | A text file renamed to `.jpg` | Pillow cannot open it as an image, so it is rejected | Rejected with: "The file is corrupted or is not a readable image."; app did not crash |

## Demo
- GitHub repository: https://github.com/sravanthi-28/Garment-Image-Analysis
- Screen-recorded demo: https://drive.google.com/file/d/1Ol3OWgCHFn6rgGxdwZfm_wTcb8NCebAw/view?usp=sharing