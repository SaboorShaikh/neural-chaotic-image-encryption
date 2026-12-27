"""Download the public test images into data/cache (they are not redistributed with the code).

    python data/download.py            # USC-SIPI misc + sequences, Kodak, BSDS500
    python data/download.py sipi kodak  # only some sets

Official sources are tried first; GitHub mirrors are used if an official server is unreachable.
Please respect the terms of each database (research use).
"""
import io, os, sys, tarfile, urllib.request

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
SIPI = ["https://sipi.usc.edu/database/{}.tar.gz",
        "https://github.com/EntropyOrg-data/usc-sipi-image-database-backup/raw/master/{}.tar.gz"]
KODAK = ["http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png",
         "https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/raw/master/PhotoCD_PCD0992/{}.png"]
BSDS = ["https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"]


def fetch(urls):
    for u in urls:
        try:
            with urllib.request.urlopen(u, timeout=60) as r:
                return r.read()
        except Exception as e:                      # try the next mirror
            print("  unavailable:", u, "-", e)
    raise RuntimeError("all sources failed")


def sipi():
    for part in ("misc", "sequences"):
        dst = os.path.join(CACHE, "sipi", part)
        if os.path.isdir(os.path.join(dst, part)):
            continue
        print("USC-SIPI", part)
        os.makedirs(dst, exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(fetch([u.format(part) for u in SIPI]))).extractall(dst, filter="data")


def kodak():
    dst = os.path.join(CACHE, "Kodak")
    os.makedirs(dst, exist_ok=True)
    for i in range(1, 25):
        f = os.path.join(dst, f"{i:02d}.png")
        if not os.path.exists(f):
            print("Kodak", i)
            open(f, "wb").write(fetch([KODAK[0].format(i), KODAK[1].format(f"{i:02d}")]))


def bsds():
    if os.path.isdir(os.path.join(CACHE, "BSDS500")):
        return
    print("BSDS500 (about 70 MB)")
    t = tarfile.open(fileobj=io.BytesIO(fetch(BSDS)))
    members = [m for m in t.getmembers() if "/images/" in m.name and m.name.endswith(".jpg")]
    t.extractall(os.path.join(CACHE, "BSDS500"), members, filter="data")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["sipi", "kodak", "bsds"]:
        globals()[name]()
