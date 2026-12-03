import io, json, pathlib
import cv2, numpy as np, pytest
from PIL import Image
from facelab import FaceDetector, PRESETS, annotate, crop_faces, load_image, encode_png, to_json, to_csv
from facelab import degrade

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "assets" / "sample_astronaut.png"
det = FaceDetector()


@pytest.fixture(scope="module")
def img():
    return load_image(SAMPLE)


def test_finds_the_face_in_the_sample(img):
    res = det.detect(img, **PRESETS["Balanced"])
    assert res.count == 1
    f = res.faces[0]
    assert 60 < f.w < 140 and 0 <= f.x < img.shape[1] and 0 <= f.y < img.shape[0]


def test_blank_image_has_no_faces():
    assert det.detect(np.full((300, 300, 3), 128, np.uint8)).count == 0


def test_boxes_stay_in_original_coordinates_when_image_is_downscaled(img):
    big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    small = det.detect(img, **PRESETS["Balanced"]).faces[0]
    res = det.detect(big, max_side=800, **PRESETS["Balanced"])
    assert res.count >= 1
    f = max(res.faces, key=lambda q: q.score)
    assert abs((f.x + f.w / 2) / 4 - (small.x + small.w / 2)) < 20


def test_empty_image_raises():
    with pytest.raises(ValueError):
        det.detect(np.zeros((0, 0, 3), np.uint8))


def test_annotate_does_not_modify_input_and_keeps_shape(img):
    res = det.detect(img, **PRESETS["Balanced"])
    before = img.copy()
    for style in ["Corners", "Box", "Ellipse", "Spotlight", "Blur (privacy)", "Pixelate (privacy)"]:
        out = annotate(img, res.faces, style)
        assert out.shape == img.shape and not np.array_equal(out, img)
    assert np.array_equal(img, before)


def test_blur_only_changes_inside_the_face_area(img):
    res = det.detect(img, **PRESETS["Balanced"])
    f = res.faces[0]
    out = annotate(img, res.faces, "Blur (privacy)")
    mask = np.ones(img.shape[:2], bool)
    mask[f.y - 5:f.y + f.h + int(f.h * 0.2), f.x - 5:f.x + f.w + 5] = False
    assert np.array_equal(out[mask], img[mask])


def test_crops_match_faces(img):
    res = det.detect(img, **PRESETS["Balanced"])
    crops = crop_faces(img, res.faces)
    assert len(crops) == res.count and all(c.size > 0 for c in crops)


def test_json_and_csv_exports(img):
    res = det.detect(img, **PRESETS["Balanced"])
    data = json.loads(to_json(res, "x.png"))
    assert data["faces_found"] == res.count and data["faces"][0]["w"] == res.faces[0].w
    assert to_csv(res).splitlines()[0] == "id,x,y,w,h,score,eyes_found"


def test_load_image_handles_webp_and_exif_rotation():
    im = Image.new("RGB", (40, 20), (200, 10, 10))
    buf = io.BytesIO(); im.save(buf, "WEBP")
    assert load_image(buf.getvalue()).shape == (20, 40, 3)
    exif = Image.Exif(); exif[0x0112] = 6
    buf = io.BytesIO(); im.save(buf, "JPEG", exif=exif)
    assert load_image(buf.getvalue()).shape == (40, 20, 3)


def test_load_image_resizes_huge_images():
    buf = io.BytesIO(); Image.new("RGB", (3000, 1000)).save(buf, "PNG")
    assert max(load_image(buf.getvalue(), max_side=1000).shape[:2]) == 1000


def test_png_encoding_round_trips(img):
    assert np.array_equal(cv2.imdecode(np.frombuffer(encode_png(img), np.uint8), cv2.IMREAD_COLOR), img)


def test_degradations_have_expected_effects(img):
    assert degrade.rotate(img, 30).shape == img.shape
    assert degrade.brightness(img, 0.5).mean() < img.mean()
    assert degrade.blur(img, 4).std() < img.std()
    assert degrade.noise(img, 20).std() != img.std()
    assert degrade.rescale(img, 0.5).shape[0] == img.shape[0] // 2
    assert np.array_equal(degrade.noise(img, 20, seed=1), degrade.noise(img, 20, seed=1))


def test_strict_preset_finds_no_more_faces_than_sensitive(img):
    assert det.detect(img, **PRESETS["Strict"]).count <= det.detect(img, **PRESETS["Sensitive"]).count
