"""Reproduce results/: detection and false-alarm rates on the scikit-image LFW subset, plus a robustness sweep.

Data: skimage.data.lfw_subset() = 100 face crops (first 100) and 100 non-face crops (last 100), 25x25 pixels.
Each crop is upscaled 4x and padded 30 px so the detector has context. This is a small, easy benchmark: centred,
tightly cropped faces. It is useful for comparing settings and for the stress test, NOT for claiming real-world accuracy.
Run:  python scripts/benchmark.py     (needs scikit-image, pandas, matplotlib: pip install -r requirements-dev.txt)
"""
import pathlib
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import skimage.data as sd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from facelab import FaceDetector, PRESETS, degrade  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
det = FaceDetector()
raw = sd.lfw_subset()
if raw.dtype != np.uint8:  # some scikit-image versions return floats in 0..1
    raw = (np.clip(raw, 0, 1) * 255).round().astype(np.uint8)
assert raw.shape == (200, 25, 25)


def prep(g):
    big = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 30, 30, 30, 30, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


IMGS = [prep(g) for g in raw]
FACES, NONFACES = IMGS[:100], IMGS[100:]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(images, params, transform=lambda x: x):
    hits = sum(det.detect(transform(im), count_eyes=False, **params).count > 0 for im in images)
    lo, hi = wilson(hits, len(images))
    return hits, lo, hi


rows = []
for name, p in PRESETS.items():
    tp, tlo, thi = rate(FACES, p)
    fp, flo, fhi = rate(NONFACES, p)
    rows.append(dict(preset=name, **p, faces_detected=tp, of_faces=100, detection_rate=tp / 100, det_ci_low=tlo, det_ci_high=thi,
                     false_alarm_images=fp, of_nonfaces=100, false_alarm_rate=fp / 100, fa_ci_low=flo, fa_ci_high=fhi))
pd.DataFrame(rows).round(3).to_csv(OUT / "preset_comparison.csv", index=False)
print(pd.DataFrame(rows)[["preset", "detection_rate", "false_alarm_rate"]].to_string(index=False))

SWEEPS = {
    "Rotation (degrees)": ([0, 10, 20, 30, 45, 60, 90], lambda im, v: degrade.rotate(im, v)),
    "Brightness (x)": ([0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0], lambda im, v: degrade.brightness(im, v)),
    "Blur (sigma px)": ([0, 1, 2, 3, 5, 8], lambda im, v: degrade.blur(im, v)),
    "Noise (sigma)": ([0, 10, 20, 40, 60], lambda im, v: degrade.noise(im, v, seed=3)),
    "Image scale (x)": ([1.0, 0.75, 0.5, 0.35, 0.25], lambda im, v: degrade.rescale(im, v)),
}
rob = []
for preset in ["Balanced", "Sensitive"]:
    for sweep, (levels, fn) in SWEEPS.items():
        for v in levels:
            hits, lo, hi = rate(FACES, PRESETS[preset], lambda im, v=v, fn=fn: fn(im, v))
            rob.append(dict(preset=preset, condition=sweep, level=v, detected=hits, n=100, detection_rate=hits / 100, ci_low=lo, ci_high=hi))
df = pd.DataFrame(rob)
df.round(3).to_csv(OUT / "robustness.csv", index=False)

fig, axs = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
col = {"Balanced": "#22d3ee", "Sensitive": "#f59e0b"}
for ax, sweep in zip(axs, SWEEPS):
    for preset in ["Balanced", "Sensitive"]:
        g = df[(df.preset == preset) & (df.condition == sweep)]
        ax.plot(g.level, g.detection_rate, marker="o", color=col[preset], label=preset)
        ax.fill_between(g.level, g.ci_low, g.ci_high, color=col[preset], alpha=.15)
    ax.set_title(sweep, fontsize=10); ax.set_ylim(0, 1.03); ax.grid(alpha=.25)
axs[0].set_ylabel("faces detected (share of 100)"); axs[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "robustness.png", dpi=140)
print(df[df.preset == "Balanced"][["condition", "level", "detection_rate"]].to_string(index=False))
