"""Drawing: boxes, corner brackets, ellipses, blur and pixelate privacy modes, spotlight and face crops."""
import cv2
import numpy as np

STYLES = ["Corners", "Box", "Ellipse", "Spotlight", "Blur (privacy)", "Pixelate (privacy)"]


def hex_to_bgr(hex_color):
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _clip(x, y, w, h, W, H):
    x0, y0 = max(0, x), max(0, y)
    return x0, y0, min(W, x + w), min(H, y + h)


def _ellipse_mask(shape, x, y, w, h):
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (x + w // 2, y + h // 2), (max(1, w // 2), max(1, int(h * 0.58))), 0, 0, 360, 255, -1)
    return m


def annotate(bgr, faces, style="Corners", color="#22d3ee", show_ids=True):
    """Return a new image with the faces marked. The input is never modified."""
    out = bgr.copy()
    H, W = out.shape[:2]
    c = hex_to_bgr(color) if isinstance(color, str) else color
    t = max(2, round(max(H, W) / 450))
    if style == "Spotlight" and faces:
        mask = np.zeros((H, W), np.uint8)
        for f in faces:
            mask = np.maximum(mask, _ellipse_mask(out.shape, f.x, f.y, f.w, f.h))
        mask = cv2.GaussianBlur(mask, (0, 0), max(3, min(H, W) / 60))
        a = (mask.astype(np.float32) / 255.0)[..., None]
        out = (out * (0.35 + 0.65 * a)).astype(np.uint8)
    for f in faces:
        x, y, w, h = f.box
        if style in ("Blur (privacy)", "Pixelate (privacy)"):
            x0, y0, x1, y1 = _clip(x, y, w, h, W, H)
            if x1 <= x0 or y1 <= y0:
                continue
            roi = out[y0:y1, x0:x1]
            if style.startswith("Blur"):
                k = max(3, (min(w, h) // 3) | 1)
                new = cv2.GaussianBlur(roi, (k, k), 0)
            else:
                bw, bh = max(1, roi.shape[1] // 10), max(1, roi.shape[0] // 10)
                new = cv2.resize(cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_LINEAR), (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = _ellipse_mask(out.shape, x, y, w, h)[y0:y1, x0:x1][..., None] > 0
            out[y0:y1, x0:x1] = np.where(m, new, roi)
            continue
        if style == "Box":
            cv2.rectangle(out, (x, y), (x + w, y + h), c, t, cv2.LINE_AA)
        elif style == "Ellipse":
            cv2.ellipse(out, (x + w // 2, y + h // 2), (w // 2, int(h * 0.58)), 0, 0, 360, c, t, cv2.LINE_AA)
        else:
            L = max(8, int(min(w, h) * 0.22))
            for (px, py, dx, dy) in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
                cv2.line(out, (px, py), (px + dx * L, py), c, t + 1, cv2.LINE_AA)
                cv2.line(out, (px, py), (px, py + dy * L), c, t + 1, cv2.LINE_AA)
        if show_ids:
            label = f"#{f.id}"
            fs = max(0.5, min(H, W) / 900)
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            ty = y - 6 if y - th - 10 > 0 else y + th + 10
            cv2.rectangle(out, (x, ty - th - 6), (x + tw + 10, ty + base - 2), c, -1)
            cv2.putText(out, label, (x + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (15, 15, 15), 2, cv2.LINE_AA)
    return out


def crop_faces(bgr, faces, margin=0.2):
    """Return a list of face crops with a margin around each box."""
    H, W = bgr.shape[:2]
    crops = []
    for f in faces:
        m = int(max(f.w, f.h) * margin)
        x0, y0, x1, y1 = _clip(f.x - m, f.y - m, f.w + 2 * m, f.h + 2 * m, W, H)
        crops.append(bgr[y0:y1, x0:x1].copy())
    return crops
