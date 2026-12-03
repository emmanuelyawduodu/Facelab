"""FaceLab: a face detection studio built on OpenCV Haar cascades. Built by Emmanuel Duodu."""
from .detector import FaceDetector, Face, DetectionResult, PRESETS
from .render import annotate, crop_faces, STYLES
from .imageio import load_image, encode_png, to_rgb
from .report import to_json, to_csv

__version__ = "1.0.0"
