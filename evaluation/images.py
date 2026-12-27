"""Loads the public test images.  data/download.py fetches them; nothing is redistributed here."""
import glob
import os
import numpy as np
from skimage.io import imread

ROOT = os.environ.get("NCI_DATA", os.path.join(os.path.dirname(__file__), "..", "data", "cache"))
# 4.2.02 and 4.2.04 are photographs cropped from a magazine for adults; they are not used.
SIPI_COLOUR = ["4.1.01", "4.1.02", "4.1.03", "4.1.04", "4.1.05", "4.1.06", "4.1.07", "4.1.08",
               "4.2.01", "4.2.03", "4.2.05", "4.2.06", "4.2.07", "house"]


def sipi(name):
    return imread(os.path.join(ROOT, "sipi", "misc", "misc", name + ".tiff"))[..., :3]


def sipi_all():
    return {n: sipi(n) for n in SIPI_COLOUR}


def kodak():
    d = glob.glob(os.path.join(ROOT, "Kodak*", "**", "*.png"), recursive=True)
    num = lambda f: int("".join(c for c in os.path.basename(f) if c.isdigit()))
    return {f"kodak-{num(f):02d}": imread(f)[..., :3] for f in sorted(d, key=num)}


def bsds(split="test", limit=None):
    d = sorted(glob.glob(os.path.join(ROOT, "BSDS500", "**", "images", split, "*.jpg"), recursive=True))
    return {"bsds-" + os.path.basename(f)[:-4]: imread(f) for f in d[:limit]}


def sequence(prefix="6.2."):
    """A greyscale image sequence from the USC-SIPI "Sequences" volume, (frames, h, w)."""
    d = sorted(glob.glob(os.path.join(ROOT, "sipi", "sequences", "sequences", prefix + "*.tiff")))
    return np.stack([imread(f) for f in d])
