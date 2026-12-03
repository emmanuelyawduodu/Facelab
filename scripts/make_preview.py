"""Render assets/preview.png: a preview graphic built from the real pipeline output (not a screenshot)."""
import pathlib, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from facelab import FaceDetector, PRESETS, annotate, load_image, to_rgb

FD = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
def font(size, bold=False):
    return ImageFont.truetype(str(FD / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)

img = load_image(ROOT / "assets" / "sample_astronaut.png")
res = FaceDetector().detect(img, **PRESETS["Balanced"])
shown = annotate(img, res.faces, "Corners", "#22d3ee")

W, H = 1600, 900
canvas = Image.new("RGB", (W, H), "#0b1220")
px = canvas.load()
for y in range(H):
    for x in range(0, W, 4):
        t = y / H
        r, g, b = int(11 + 9 * (1 - t)), int(18 + 30 * (1 - t) * (1 - x / W * 0.6)), int(32 + 24 * (1 - t))
        for k in range(4):
            px[x + k, y] = (r, g, b)
d = ImageDraw.Draw(canvas)

def text_fits(txt, f, maxw):
    return d.textbbox((0, 0), txt, font=f)[2] <= maxw

d.rounded_rectangle((40, 30, W - 40, 165), 22, fill="#102a36", outline="#1f4b5c", width=2)
d.text((75, 50), "Face", font=font(58, True), fill="#f1f5f9")
fw = d.textbbox((0, 0), "Face", font=font(58, True))[2]
d.text((75 + fw, 50), "Lab", font=font(58, True), fill="#22d3ee")
sub = "Face detection studio: tune, stress-test, export."
assert text_fits(sub, font(22), 700)
d.text((78, 120), sub, font=font(22), fill="#94a3b8")
x = 860
for chip in ["OpenCV Haar cascade", "Privacy blur", "Stress test"]:
    f = font(20); tw = d.textbbox((0, 0), chip, font=f)[2]
    d.rounded_rectangle((x, 62, x + tw + 30, 104), 21, fill="#082f49", outline="#155e75", width=2)
    d.text((x + 15, 70), chip, font=f, fill="#67e8f9"); x += tw + 46
assert x < W - 40

def panel(x0, im, caption):
    d.rounded_rectangle((x0, 190, x0 + 580, 790), 20, fill="#0f172a", outline="#1e293b", width=2)
    pil = Image.fromarray(to_rgb(im)).resize((560, 560), Image.LANCZOS)
    canvas.paste(pil, (x0 + 10, 200))
    d.text((x0 + 14, 760), caption, font=font(20), fill="#94a3b8")
panel(40, img, "Original")
panel(640, shown, "Corners  |  preset: Balanced")

cards = [("Faces found", str(res.count)), ("Detection time", f"{res.elapsed_ms:.0f} ms"), ("Image size", f"{res.width} x {res.height}"), ("Largest face", f"{max(f.w for f in res.faces)} px")]
for i, (lab, val) in enumerate(cards):
    y0 = 190 + i * 155
    d.rounded_rectangle((1245, y0, 1560, y0 + 135), 18, fill="#0f172a", outline="#1e293b", width=2)
    d.text((1268, y0 + 22), lab, font=font(20), fill="#94a3b8")
    assert text_fits(val, font(40, True), 270)
    d.text((1268, y0 + 62), val, font=font(40, True), fill="#f8fafc")

tabs = ["Studio", "Stress test", "Benchmark", "How it works", "Ethics and limits"]
x = 40
for i, t in enumerate(tabs):
    f = font(19, i == 0); tw = d.textbbox((0, 0), t, font=f)[2]
    d.rounded_rectangle((x, 805, x + tw + 34, 845), 12, fill="#0b3b4a" if i == 0 else "#111827", outline="#155e75" if i == 0 else "#1e293b", width=2)
    d.text((x + 17, 813), t, font=f, fill="#67e8f9" if i == 0 else "#94a3b8"); x += tw + 48
foot = "Built by Emmanuel Duodu"
d.text((W - 40 - d.textbbox((0, 0), foot, font=font(22, True))[2], 812), foot, font=font(22, True), fill="#67e8f9")
d.text((40, 868), "Preview graphic generated from the real pipeline output by scripts/make_preview.py (not a screenshot).", font=font(15), fill="#475569")
canvas.save(ROOT / "assets" / "preview.png", optimize=True)
print("saved", canvas.size)
