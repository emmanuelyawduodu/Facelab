"""Face detector: OpenCV Haar cascade wrapped with presets, scoring, eye counting and size handling."""
from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

DATA = pathlib.Path(__file__).parent / "data"

# scale_factor: image-pyramid step; min_neighbors: overlapping hits needed; min_size: smallest face in pixels
PRESETS = {
    "Balanced": dict(scale_factor=1.1, min_neighbors=5, min_size=40),
    "Sensitive": dict(scale_factor=1.05, min_neighbors=3, min_size=24),
    "Strict": dict(scale_factor=1.2, min_neighbors=8, min_size=60),
    "Original 11-line script": dict(scale_factor=1.3, min_neighbors=4, min_size=1),
}


@dataclass
class Face:
    id: int
    x: int
    y: int
    w: int
    h: int
    score: float
    eyes: int

    @property
    def box(self):
        return self.x, self.y, self.w, self.h

    def to_dict(self):
        return dict(id=self.id, x=self.x, y=self.y, w=self.w, h=self.h, score=round(self.score, 3), eyes_found=self.eyes)


@dataclass
class DetectionResult:
    faces: list = field(default_factory=list)
    width: int = 0
    height: int = 0
    elapsed_ms: float = 0.0
    params: dict = field(default_factory=dict)

    @property
    def count(self):
        return len(self.faces)


class FaceDetector:
    def __init__(self, cascade_path=None):
        self.face = cv2.CascadeClassifier(str(cascade_path or DATA / "haarcascade_frontalface_default.xml"))
        if self.face.empty():
            raise FileNotFoundError("Face cascade could not be loaded. Check facelab/data/haarcascade_frontalface_default.xml")
        eye = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        self.eye = None if eye.empty() else eye

    def detect(self, bgr, scale_factor=1.1, min_neighbors=5, min_size=40, equalize=True, count_eyes=True, max_side=1600):
        """Detect frontal faces. Boxes are returned in the coordinates of the image you passed in."""
        if bgr is None or bgr.size == 0:
            raise ValueError("Empty image")
        t0 = time.perf_counter()
        h0, w0 = bgr.shape[:2]
        k = min(1.0, max_side / max(h0, w0))
        work = cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
        if equalize:
            gray = cv2.equalizeHist(gray)
        ms = max(1, int(round(min_size * k)))
        out = self.face.detectMultiScale3(gray, scaleFactor=float(scale_factor), minNeighbors=int(min_neighbors),
                                          minSize=(ms, ms), outputRejectLevels=True)
        rects = np.asarray(out[0]).reshape(-1, 4)
        weights = np.asarray(out[2], dtype=float).reshape(-1) if len(rects) else np.zeros(0)
        order = np.argsort(rects[:, 0]) if len(rects) else []
        faces = []
        for i, j in enumerate(order, 1):
            x, y, w, h = (rects[j] / k).round().astype(int).tolist()
            eyes = self._count_eyes(gray, rects[j]) if (count_eyes and self.eye is not None) else 0
            faces.append(Face(i, x, y, w, h, float(weights[j]), eyes))
        params = dict(scale_factor=scale_factor, min_neighbors=min_neighbors, min_size=min_size, equalize=equalize)
        return DetectionResult(faces, w0, h0, (time.perf_counter() - t0) * 1000, params)

    def _count_eyes(self, gray, rect):
        x, y, w, h = [int(v) for v in rect]
        roi = gray[y:y + int(h * 0.6), x:x + w]
        if roi.size == 0:
            return 0
        m = max(4, w // 8)
        found = self.eye.detectMultiScale(roi, 1.1, 5, minSize=(m, m))
        return int(min(2, len(found)))
