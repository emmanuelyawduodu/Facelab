# FaceLab: Face Detection Studio

![FaceLab preview](assets/preview.png)

**Live demo:** [facelab-ai.streamlit.app](https://facelab-ai.streamlit.app) &nbsp;|&nbsp; [![tests](https://github.com/emmanuelyawduodu/Facelab/actions/workflows/ci.yml/badge.svg)](https://github.com/emmanuelyawduodu/Facelab/actions/workflows/ci.yml)

FaceLab turns an 11-line OpenCV script into a tested, documented app. Upload a photo, use your camera or try the sample, tune the detector, hide faces with a privacy blur, test its robustness with, lighting, blur and noise, and export the results. **It detects where faces are. cannot identify anyone.**

## Why this project
The original script drew boxes around faces with fixed settings and crashed on a bad path. This version asks the questions an engineer should ask: *How well does it work? When does it fail? What settings help?* The answers are measured in `results/` and reproducible with one command.

## Features
- **Studio:** upload, camera or sample image; presets and advanced settings; six display styles (corners, box, ellipse, spotlight, **blur**, **pixelate**).
- **Exports:** annotated PNG, JSON, CSV and a ZIP of face crops.
- **Stress test:** rotate, darken, blur, add noise or shrink your own image and watch the face count change.
- **Benchmark:** reproducible detection and false-alarm rates with 95% confidence intervals.
- **Engineering:** a typed library (`facelab/`), command line tool, 13 automated tests, CI workflow, EXIF-aware image loading, friendly errors.

## Quick start
```bash
git clone https://github.com/emmanuelyawduodu/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Command line:
```bash
python -m facelab photo.jpg --preset Balanced --style "Blur (privacy)" --out result.png --json result.json
```

Python:
```python
from facelab import FaceDetector, PRESETS, load_image, annotate
img = load_image("photo.jpg")
result = FaceDetector().detect(img, **PRESETS["Balanced"])
print(result.count, [f.to_dict() for f in result.faces])
```

## Results
All numbers below come from `python scripts/benchmark.py` (fixed data, no randomness except seeded noise). Data: the 100 face crops and 100 non-face crops in scikit-image's LFW subset, upscaled 4x with padding.

| Preset | Scale factor | Min neighbors | Min size | Faces found | False alarms (non-face images) |
|---|---|---|---|---|---|
| Balanced | 1.1 | 5 | 40 | 98/100 | 0/100 |
| Sensitive | 1.05 | 3 | 24 | 99/100 | 3/100 |
| Strict | 1.2 | 8 | 60 | 94/100 | 0/100 |
| Original 11-line script | 1.3 | 4 | 1 | 95/100 | 0/100 |

What the stress test shows (Balanced preset, share of 100 faces still found):

| Condition | Result |
|---|---|
| Rotation | 98% upright, 96% at 10 degrees, **49% at 20 degrees, 5% at 30 degrees** |
| Image shrunk to 0.35x | **1%** with Balanced (faces fall below its 40 px minimum) vs 97% with Sensitive (24 px minimum) |
| Blur (sigma 8 px) | 67% Balanced, 77% Sensitive |
| Noise (sigma 60) | 92% Balanced, 95% Sensitive |
| Darkening to 0.2x brightness | 99% with lighting equalization on, **51% with it off** (`results/equalization_ablation.csv`) |

Takeaways: Haar cascades are weak on tilted faces, a wrong minimum-size setting can silently hide small faces, and a one-line histogram equalization step makes the detector far more robust to dark photos. Charts are in `results/robustness.png`.

## Limitations (please read)
- **The benchmark is easy:** tiny, tightly cropped, front-facing faces. It compares settings. It does not measure real-world accuracy on crowds, masks, glasses, side views or different skin tones and ages.
- Haar cascades are an older method. Modern deep-learning detectors are generally more accurate on small, rotated or partly hidden faces; adding one and comparing it is the next step.
- Detection is not recognition. See *Ethics* in the app.
- The preview image is a graphic generated from real output, not a screenshot.

## Project structure
```
streamlit_app.py        the app (tabs: Studio, Stress test, Benchmark, How it works, Ethics)
facelab/                detector, rendering, image IO, degradations, exports, CLI
scripts/                benchmark.py, ablation_equalize.py, make_preview.py, make_sample.py
tests/                  13 pytest tests
results/                benchmark CSVs and charts
assets/                 sample image and preview
```

## Tests
```bash
python -m pip install -r requirements-dev.txt
python -m pytest
python scripts/benchmark.py
```

## Deploy on Streamlit Community Cloud
Push the repository to GitHub, create the app at [share.streamlit.io](https://share.streamlit.io) with `streamlit_app.py` as the main file. `requirements.txt` uses `opencv-python-headless`, as Streamlit recommends for hosted OpenCV apps.

## Roadmap
- Add a deep-learning detector (for example a small ONNX face model) and compare it with the cascade on the same benchmark.
- Evaluate on a larger, more varied labelled dataset with an error breakdown by condition.
- Add rotation-aware detection and a speed comparison.

## Credits
- Started from the "11 line face recognition" OpenCV demo (tutorial at itsaihub.com). This project is a rewrite and extension; see `NOTICE.md`.
- Face cascade: OpenCV Haar cascade (`haarcascade_frontalface_default.xml`).
- Sample image: astronaut photo of Eileen Collin from NASA (public domain), via scikit-image.
- Benchmark data: Labeled Faces in the Wild subset shipped with scikit-image.

Built by **Emmanuel Duodu** ([@emmanuelyawduodu](https://github.com/emmanuelyawduodu)).
