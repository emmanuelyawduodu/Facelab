"""Controlled image degradations used by the stress test and the benchmark."""
import cv2
import numpy as np


def rotate(bgr, angle):
    if angle % 360 == 0:
        return bgr.copy()
    h, w = bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def brightness(bgr, factor):
    return np.clip(bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def blur(bgr, sigma):
    return bgr.copy() if sigma <= 0 else cv2.GaussianBlur(bgr, (0, 0), sigma)


def noise(bgr, sigma, seed=0):
    if sigma <= 0:
        return bgr.copy()
    n = np.random.default_rng(seed).normal(0, sigma, bgr.shape)
    return np.clip(bgr.astype(np.float32) + n, 0, 255).astype(np.uint8)


def rescale(bgr, factor):
    if factor >= 1:
        return bgr.copy()
    return cv2.resize(bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


def apply_all(bgr, angle=0, bright=1.0, blur_sigma=0.0, noise_sigma=0.0, scale=1.0, seed=0):
    out = rescale(bgr, scale)
    out = rotate(out, angle)
    out = brightness(out, bright)
    out = blur(out, blur_sigma)
    return noise(out, noise_sigma, seed)
