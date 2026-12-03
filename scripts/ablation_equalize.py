"""Does histogram equalization help? Detection rate on 100 LFW-subset faces at several brightness levels, equalize on vs off."""
import pathlib, sys
import cv2, numpy as np, pandas as pd, skimage.data as sd
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from facelab import FaceDetector, PRESETS, degrade

det = FaceDetector()
raw = sd.lfw_subset()
if raw.dtype != np.uint8:
    raw = (np.clip(raw, 0, 1) * 255).round().astype(np.uint8)


def prep(g):
    b = cv2.resize(g, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    b = cv2.copyMakeBorder(b, 30, 30, 30, 30, cv2.BORDER_REPLICATE)
    return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)


faces = [prep(g) for g in raw[:100]]
rows = []
for f in (0.2, 0.35, 0.5, 1.0, 1.5, 2.0):
    for eq in (True, False):
        n = sum(det.detect(degrade.brightness(im, f), count_eyes=False, equalize=eq, **PRESETS["Balanced"]).count > 0 for im in faces)
        rows.append(dict(brightness=f, equalize=eq, detected_of_100=n))
out = ROOT / "results"
out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / "equalization_ablation.csv", index=False)
print(pd.DataFrame(rows).pivot(index="brightness", columns="equalize", values="detected_of_100"))
