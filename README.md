# Garment Image Analysis & Preprocessing

Cognirex Solutions – AI/ML Intern Mini Assignment 02.
A Streamlit app that validates and preprocesses garment images, estimates the garment's location with a
bounding box, estimates foreground/background proportions, and reports image statistics, all with traditional
OpenCV / NumPy techniques (no deep learning).

> **Important:** this is a learning exercise. Garment location and the foreground/background split are
> **heuristic estimates**, not semantic segmentation, and are not guaranteed to be correct.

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

## Project structure