"""FaceLab | Face-finding studio - built by Emmanuel Duodu.
Upload a photo, use your camera or try the sample. Tune the algorithm, switch visual styles (including privacy blur),
stress-test it with rotation / light / blur / noise, and export results as PNG, JSON or CSV.
Images are processed in memory and are not stored.
"""
import io
import pathlib
import zipfile

import cv2
import pandas as pd
import streamlit as st

from facelab import FaceDetector, PRESETS, STYLES, annotate, crop_faces, encode_png, load_image, to_csv, to_json, to_rgb
from facelab import degrade

ROOT = pathlib.Path(__file__).resolve().parent
st.set_page_config(page_title="FaceLab | Emmanuel Duodu", page_icon="\U0001F50D", layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ theme (light / dark toggle)
dark = st.sidebar.toggle("Dark mode", value=True)

DARK = dict(bg1="#0e3a47", bg2="#0b1220", bg3="#080c16", side="#0f172a", card="rgba(15,23,42,.75)",
            border="#1e293b", text="#e2e8f0", sub="#94a3b8", head="#f1f5f9", accent="#22d3ee", chip="#67e8f9", chipbg="rgba(8,47,73,.45)", chipbd="#155e75")
LIGHT = dict(bg1="#cffafe", bg2="#f1f5f9", bg3="#e2e8f0", side="#ffffff", card="rgba(255,255,255,.92)",
             border="#cbd5e1", text="#0f172a", sub="#475569", head="#0f172a", accent="#0891b2", chip="#0e7490", chipbg="rgba(207,250,254,.7)", chipbd="#67e8f9")
P = DARK if dark else LIGHT

CSS = """
<style>
  #MainMenu, footer{visibility:hidden}
  [data-testid="stHeader"]{background:transparent}
  .stApp{background:radial-gradient(1200px 500px at 15% -10%,@bg1@ 0%,@bg2@ 45%,@bg3@ 100%)}
  [data-testid="stSidebar"]{background:@side@}
  .stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4{color:@text@}
  [data-testid="stCaptionContainer"], [data-testid="stMetricLabel"]{color:@sub@}
  [data-testid="stMetricValue"]{color:@head@}
  .block-container{padding-top:1.2rem;max-width:1280px}
  .hero{padding:26px 30px;border-radius:18px;border:1px solid @border@;
        background:linear-gradient(120deg,@chipbg@,@card@)}
  .hero h1{margin:0;font-size:2.3rem;letter-spacing:-.02em;color:@head@}
  .hero h1 span{color:@accent@}
  .hero p{margin:.35rem 0 0;color:@sub@;font-size:1.02rem}
  .chip{display:inline-block;margin:10px 8px 0 0;padding:4px 11px;border-radius:999px;font-size:.78rem;
        color:@chip@;border:1px solid @chipbd@;background:@chipbg@}
  [data-testid="stMetric"]{background:@card@;border:1px solid @border@;border-radius:14px;padding:14px 16px}
  .stTabs [data-baseweb="tab-list"]{gap:6px}
  .stTabs [data-baseweb="tab"]{background:@card@;border-radius:10px 10px 0 0;padding:8px 16px}
  [data-baseweb="select"] > div, [data-baseweb="input"] > div{background:@card@;color:@text@}
  .card{padding:16px 18px;border-radius:14px;border:1px solid @border@;background:@card@}
  .foot{text-align:center;color:@sub@;font-size:.82rem;padding:22px 0 8px}
  .foot b{color:@chip@}
</style>
"""
for k, v in P.items():
    CSS = CSS.replace(f"@{k}@", v)
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_detector():
    return FaceDetector()


detector = get_detector()

st.markdown(
    """
    <div class="hero">
      <h1>Face<span>Lab</span></h1>
      <p>A face-finding studio: tune the algorithm, stress-test it, and export the results. It only locates faces and never identifies anyone.</p>
      <span class="chip">OpenCV Haar cascade</span><span class="chip">Privacy blur</span>
      <span class="chip">Stress test</span><span class="chip">Reproducible benchmark</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### Image")
    source = st.radio("Source", ["Sample image", "Upload", "Camera"], label_visibility="collapsed")
    st.markdown("### Algorithm")
    preset = st.selectbox("Preset", list(PRESETS), index=0, help="Balanced is a good start. Sensitive finds more faces but can add false alarms. Strict is the opposite.")
    base = PRESETS[preset]
    with st.expander("Advanced settings"):
        scale_factor = st.slider("Scale factor", 1.02, 1.5, float(base["scale_factor"]), 0.01, help="Smaller = slower and more thorough.")
        min_neighbors = st.slider("Min neighbors", 1, 12, int(base["min_neighbors"]), help="Higher = fewer false alarms, may miss faces.")
        min_size = st.slider("Smallest face (px)", 1, 200, int(base["min_size"]), help="Ignore faces smaller than this.")
        equalize = st.checkbox("Even out lighting (histogram equalization)", value=True)
        count_eyes = st.checkbox("Count eyes inside each face", value=True)
    st.markdown("### Display")
    style = st.selectbox("Style", STYLES, index=0, help="Blur and Pixelate hide faces for privacy.")
    color = st.color_picker("Accent colour", "#22D3EE")
    show_ids = st.checkbox("Show face numbers", value=True)
    st.caption("Images are processed in memory and are not stored.")

params = dict(scale_factor=scale_factor, min_neighbors=min_neighbors, min_size=min_size)

# ------------------------------------------------------------------ input
data, name = None, None
if source == "Sample image":
    data, name = (ROOT / "assets" / "sample_astronaut.png").read_bytes(), "sample_astronaut.png"
elif source == "Upload":
    up = st.file_uploader("Drop a photo here", type=["png", "jpg", "jpeg", "webp", "bmp"])
    if up:
        data, name = up.getvalue(), up.name
else:
    cam = st.camera_input("Take a photo")
    if cam:
        data, name = cam.getvalue(), "camera.png"

tab_studio, tab_stress, tab_bench, tab_how, tab_ethics = st.tabs(["Studio", "Stress test", "Benchmark", "How it works", "Ethics and limits"])

img = None
if data is not None:
    try:
        img = load_image(data, max_side=2400)
    except Exception:
        st.error("That file could not be read as an image. Try a PNG, JPG or WEBP photo.")

# ------------------------------------------------------------------ studio
with tab_studio:
    if img is None:
        st.markdown('<div class="card">Choose <b>Upload</b> or <b>Camera</b> in the sidebar, or use the sample image to see how it works.</div>', unsafe_allow_html=True)
    else:
        res = detector.detect(img, equalize=equalize, count_eyes=count_eyes, **params)
        shown = annotate(img, res.faces, style, color, show_ids)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Faces found", res.count)
        c2.metric("Processing time", f"{res.elapsed_ms:.0f} ms")
        c3.metric("Image size", f"{res.width} x {res.height}")
        c4.metric("Largest face", f"{max((f.w for f in res.faces), default=0)} px")
        st.write("")
        left, right = st.columns(2)
        left.image(to_rgb(img), caption="Original", use_container_width=True)
        right.image(to_rgb(shown), caption=f"{style} | preset: {preset}", use_container_width=True)
        if res.count == 0:
            st.warning("No faces found. Try the Sensitive preset, lower the smallest face size, or use a photo where faces look straight at the camera.")
        else:
            st.markdown("#### Faces")
            crops = crop_faces(img, res.faces)
            for start in range(0, len(crops), 6):
                row = st.columns(6)
                for col, f, c in zip(row, res.faces[start:start + 6], crops[start:start + 6]):
                    col.image(to_rgb(c), caption=f"#{f.id} | {f.w}px | eyes {f.eyes}", use_container_width=True)
        st.markdown("#### Export")
        d1, d2, d3, d4 = st.columns(4)
        stem = pathlib.Path(name).stem
        d1.download_button("Annotated image (PNG)", encode_png(shown), f"{stem}_facelab.png", "image/png", use_container_width=True)
        d2.download_button("Results (JSON)", to_json(res, name), f"{stem}_facelab.json", "application/json", use_container_width=True)
        d3.download_button("Results (CSV)", to_csv(res), f"{stem}_facelab.csv", "text/csv", use_container_width=True)
        if res.count:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for f, c in zip(res.faces, crop_faces(img, res.faces)):
                    z.writestr(f"face_{f.id}.png", encode_png(c))
            d4.download_button("Face crops (ZIP)", buf.getvalue(), f"{stem}_faces.zip", "application/zip", use_container_width=True)
        with st.expander("Details table"):
            if res.count:
                st.dataframe(pd.DataFrame([f.to_dict() for f in res.faces]), use_container_width=True, hide_index=True)
            st.json(res.params)

# ------------------------------------------------------------------ stress test
with tab_stress:
    st.markdown("Degrade the current image and watch the algorithm cope. This shows where Haar cascades struggle.")
    if img is None:
        st.info("Load an image first.")
    else:
        work = img
        if max(work.shape[:2]) > 900:
            k = 900 / max(work.shape[:2])
            work = cv2.resize(work, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        s1, s2, s3, s4, s5 = st.columns(5)
        angle = s1.slider("Rotation (deg)", -90, 90, 0, 5)
        bright = s2.slider("Brightness (x)", 0.2, 2.5, 1.0, 0.05)
        blur_sigma = s3.slider("Blur (sigma)", 0.0, 10.0, 0.0, 0.5)
        noise_sigma = s4.slider("Noise (sigma)", 0, 60, 0, 5)
        scale = s5.slider("Image scale (x)", 0.2, 1.0, 1.0, 0.05)
        base_res = detector.detect(work, equalize=equalize, count_eyes=False, **params)
        deg = degrade.apply_all(work, angle, bright, blur_sigma, noise_sigma, scale)
        dres = detector.detect(deg, equalize=equalize, count_eyes=False, **params)
        m1, m2 = st.columns(2)
        m1.metric("Faces in the clean image", base_res.count)
        m2.metric("Faces after degradation", dres.count, delta=dres.count - base_res.count)
        a, b = st.columns(2)
        a.image(to_rgb(annotate(work, base_res.faces, "Box", color, show_ids)), caption="Clean", use_container_width=True)
        b.image(to_rgb(annotate(deg, dres.faces, "Box", color, show_ids)), caption="Degraded", use_container_width=True)

# ------------------------------------------------------------------ benchmark
with tab_bench:
    st.markdown("These results come from `scripts/benchmark.py`. Run it to reproduce them.")
    pc, rb, png = ROOT / "results" / "preset_comparison.csv", ROOT / "results" / "robustness.csv", ROOT / "results" / "robustness.png"
    if pc.exists():
        st.markdown("#### Presets on 100 face crops and 100 non-face crops")
        t = pd.read_csv(pc)[["preset", "scale_factor", "min_neighbors", "min_size", "detection_rate", "false_alarm_rate"]]
        st.dataframe(t, use_container_width=True, hide_index=True)
    if png.exists():
        st.markdown("#### Robustness (share of 100 faces still found, with 95% intervals)")
        st.image(str(png), use_container_width=True)
    if rb.exists():
        with st.expander("Raw robustness numbers"):
            st.dataframe(pd.read_csv(rb), use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="card"><b>Read this carefully.</b> The benchmark uses 25 x 25 pixel, tightly cropped, front-facing faces from the scikit-image LFW subset, '
        'so it is easy. It compares settings. It does <b>not</b> measure accuracy on real photos with crowds, masks, glasses, side views or varied skin tones.</div>',
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------ how it works
with tab_how:
    st.markdown(
        """
        #### Pipeline
        1. **Load**: read the image, fix phone rotation (EXIF), convert to a standard colour format.
        2. **Prepare**: convert to grey, optionally even out the lighting (histogram equalization), shrink very large images for speed.
        3. **Search**: slide a window over the image at many sizes (an image pyramid). A trained cascade of simple Haar features rejects non-faces quickly and keeps what survives (Viola and Jones, 2001).
        4. **Filter**: keep a box only if enough neighbouring windows agree (*min neighbors*) and it is bigger than *smallest face*.
        5. **Describe**: score each face, optionally count eyes in the upper part of the box, map boxes back to the original size.
        6. **Render and export**: draw boxes, blur or pixelate for privacy, and save PNG, JSON, CSV or face crops.

        #### The three settings that matter
        - **Scale factor**: how finely face sizes are searched. Smaller finds more but is slower.
        - **Min neighbors**: how many overlapping hits are needed. Higher means fewer false alarms and more misses.
        - **Smallest face**: ignores anything smaller than this many pixels.

        #### Extending the original
        The project began as an 11-line script that drew boxes with fixed settings. This version adds a tested library, presets, error handling, privacy modes, exports, a stress test and a benchmark.
        """
    )

# ------------------------------------------------------------------ ethics
with tab_ethics:
    st.markdown(
        """
        #### What this app does not do
        - It does **not** recognise or identify people. It only finds where faces are.
        - It does not store your images. They are processed in memory for the current session.

        #### Known limits
        - Works best on **front-facing** faces in decent light. Tilted heads (about 20 degrees or more) are often missed, as the benchmark shows.
        - Haar cascades are an older method. Modern deep-learning models are usually more accurate, especially on small, rotated or partly hidden faces.
        - Results can differ across skin tones, ages and image conditions. Test on your own data before relying on any result.

        #### Responsible use
        Only process photos you have the right to use. Use the privacy blur when sharing images of other people.
        """
    )

st.markdown('<div class="foot">Built by <b>Emmanuel Duodu</b> | Python, OpenCV and Streamlit</div>', unsafe_allow_html=True)
