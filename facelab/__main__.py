"""Command line: python -m facelab photo.jpg --preset Balanced --style Corners --out result.png --json result.json"""
import argparse
import pathlib
import sys

import cv2

from .detector import FaceDetector, PRESETS
from .imageio import load_image
from .render import annotate, STYLES
from .report import to_json


def main(argv=None):
    ap = argparse.ArgumentParser(prog="facelab", description="Detect faces in an image.")
    ap.add_argument("image")
    ap.add_argument("--preset", choices=list(PRESETS), default="Balanced")
    ap.add_argument("--style", choices=STYLES, default="Corners")
    ap.add_argument("--out", help="save the annotated image here")
    ap.add_argument("--json", help="save results as JSON here")
    a = ap.parse_args(argv)
    path = pathlib.Path(a.image)
    if not path.exists():
        sys.exit(f"File not found: {path}")
    try:
        img = load_image(path)
    except Exception as e:
        sys.exit(f"Could not read the image: {e}")
    res = FaceDetector().detect(img, **PRESETS[a.preset])
    print(f"{res.count} face(s) found in {res.elapsed_ms:.0f} ms ({res.width}x{res.height})")
    for f in res.faces:
        print(f"  #{f.id}: x={f.x} y={f.y} w={f.w} h={f.h} score={f.score:.2f} eyes={f.eyes}")
    if a.out:
        cv2.imwrite(a.out, annotate(img, res.faces, a.style))
        print("saved", a.out)
    if a.json:
        pathlib.Path(a.json).write_text(to_json(res, path.name), encoding="utf-8")
        print("saved", a.json)


if __name__ == "__main__":
    main()
