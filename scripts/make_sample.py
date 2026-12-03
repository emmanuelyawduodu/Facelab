"""Write assets/sample_astronaut.png (NASA public-domain image shipped with scikit-image)."""
import pathlib
import skimage.data as sd
from PIL import Image
out = pathlib.Path(__file__).resolve().parents[1] / "assets"
out.mkdir(exist_ok=True)
Image.fromarray(sd.astronaut()).save(out / "sample_astronaut.png")
