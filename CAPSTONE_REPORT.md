# FaceLab capstone report

**Author:** Emmanuel Duodu

## Problem
A short OpenCV script detects faces but gives no way to judge how reliable it is, tune it, or use it safely. The goal: turn it into a tested application and measure where it works and where it fails.

## What I built
- A Python library (`facelab`) around an OpenCV Haar cascade, with presets, scoring, eye counting, large-image handling and exports.
- A Streamlit app with a studio view, privacy blur and pixelate modes, a live stress test, benchmark results and an ethics and limits page.
- 13 automated tests, a command line tool and a CI workflow.
- A reproducible benchmark and two experiments.

## Method
Data: scikit-image LFW subset (100 face crops, 100 non-face crops, 25 x 25 px), upscaled 4x and padded. Metrics: share of face images with at least one detection, share of non-face images with a false detection, 95% Wilson intervals. Experiments: four presets; robustness sweeps (rotation, brightness, blur, noise, scale); an ablation of histogram equalization.

## Results
- Balanced: 98/100 faces found, 0/100 false alarms. Sensitive: 99/100 and 3/100. Strict: 94/100 and 0/100. The original script settings: 95/100 and 0/100.
- Rotation is the main weakness: 96% at 10 degrees, 49% at 20, 5% at 30.
- A minimum-size setting of 40 px hides faces in images shrunk to 0.35x (1% found), while the Sensitive preset still finds 97%.
- Lighting equalization raises detection of very dark images (0.2x brightness) from 51% to 99%.

## Limitations
The benchmark is small and easy, so it supports comparing settings, not claims of real-world accuracy. Haar cascades are dated; no fairness analysis across demographic groups was possible with this data.

## Next steps
Add a deep-learning detector and compare on the same benchmark; evaluate on a larger labelled set with error analysis; add rotation-aware detection.

## Skills shown
Python packaging and testing, computer vision with OpenCV, experiment design with confidence intervals, honest reporting of limits, data app design with Streamlit, privacy-aware features.
