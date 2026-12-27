"""Command line interface.

    python -m nci keygen KEYFILE
    python -m nci encrypt IMAGE OUT.nci KEYFILE [--model light|full] [--tile 64]
    python -m nci decrypt IN.nci OUT.png KEYFILE
    python -m nci info IN.nci
"""
import argparse
import os
import sys
import numpy as np
from . import container


def _read(path):
    if path.lower().endswith((".dcm", ".dicom")):
        import pydicom
        return pydicom.dcmread(path).pixel_array
    if path.lower().endswith(".npy"):
        return np.load(path)
    from skimage.io import imread
    return imread(path)


def _write(path, a):
    if path.lower().endswith(".npy"):
        np.save(path, a)
    else:
        from skimage.io import imsave
        imsave(path, a, check_contrast=False)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nci", description="Neural-chaotic authenticated image encryption")
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen"); k.add_argument("keyfile")
    e = sub.add_parser("encrypt"); e.add_argument("image"); e.add_argument("out"); e.add_argument("keyfile")
    e.add_argument("--model", default="full", choices=["full", "light"])
    e.add_argument("--tile", type=int, default=0, help="encrypt independent authenticated tiles of this size")
    e.add_argument("--no-hybrid", action="store_true", help="use the neural-chaotic keystream alone")
    d = sub.add_parser("decrypt"); d.add_argument("blob"); d.add_argument("out"); d.add_argument("keyfile")
    i = sub.add_parser("info"); i.add_argument("blob")
    a = ap.parse_args(argv)
    if a.cmd == "keygen":
        fd = os.open(a.keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, container.new_key()); os.close(fd)
        return 0
    if a.cmd == "info":
        b = open(a.blob, "rb").read()
        print(container.parse(b)[0] if b[:4] == container.MAGIC else b[:4])
        return 0
    key = open(a.keyfile, "rb").read()
    if a.cmd == "encrypt":
        img = _read(a.image)
        blob = container.encrypt_tiles(img, key, a.tile, a.model, not a.no_hybrid) if a.tile else \
            container.encrypt(img, key, a.model, not a.no_hybrid)
        open(a.out, "wb").write(blob)
        return 0
    blob = open(a.blob, "rb").read()
    if blob[:4] == container.TMAGIC:
        img, ok = container.decrypt_tiles(blob, key)
        if not ok.all():
            print(f"warning: {100 * (1 - ok.mean()):.1f} % of the image failed authentication and is blank", file=sys.stderr)
    else:
        img = container.decrypt(blob, key)
    _write(a.out, img)
    return 0
