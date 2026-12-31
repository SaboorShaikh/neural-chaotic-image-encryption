"""Quick demo of NCI for a class: encrypt an image, show the cipher, decrypt it, and run three checks.

    python demo.py                 # uses a built-in test photo
    python demo.py my_photo.png    # or your own image
    python demo.py my_photo.png --model full

Needs only: pip install numpy scikit-image matplotlib
Writes demo_output.png (plain | cipher | decrypted) next to this file.
"""
import argparse
import os
import time

import numpy as np
from nci import container


def entropy(a):
    p = np.bincount(np.asarray(a, np.uint8).ravel(), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="image file (PNG, JPG, ...); default: a built-in test photo")
    ap.add_argument("--model", default="light", choices=["light", "full"])
    args = ap.parse_args()

    if args.image:
        from skimage.io import imread
        img = imread(args.image)
        name = os.path.basename(args.image)
    else:
        from skimage import data
        img = data.astronaut()
        name = "built-in test photo (astronaut)"
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]                                   # drop the alpha channel
    img = np.ascontiguousarray(img.astype(np.uint8) if img.dtype != np.uint16 else img)
    print(f"Image: {name}, {img.shape}, {img.dtype}")

    key = container.new_key()                                 # 256-bit master key
    print(f"Key (keep secret): {key.hex()[:16]}...")

    t = time.perf_counter()
    blob = container.encrypt(img, key, args.model)
    t_enc = time.perf_counter() - t
    cipher = container.cipher_view(blob)
    print(f"\n1. Encrypted with the {args.model} model in {t_enc:.2f} s ({len(blob):,} bytes)")
    print(f"   Entropy: plain {entropy(img):.4f}, cipher {entropy(cipher):.4f} (ideal 8)")

    t = time.perf_counter()
    out = container.decrypt(blob, key)
    t_dec = time.perf_counter() - t
    same = out.shape == img.shape and bool((out == img).all())
    print(f"2. Decrypted in {t_dec:.2f} s. Identical to the original: {'YES' if same else 'NO'}")

    img2 = img.copy()
    img2.flat[img2.size // 2] ^= 1                            # change one bit of one pixel
    c2 = container.cipher_view(container.encrypt(img2, key, args.model))
    npcr = 100 * float((c2 != cipher).mean())
    print(f"3. One plain bit changed, same key: {npcr:.2f}% of cipher bytes changed (NPCR, ideal 99.61%)")

    bad = bytearray(blob)
    bad[-1] ^= 1                                              # flip one bit of the file
    try:
        container.decrypt(bytes(bad), key)
        print("4. Tampered file: NOT detected")
    except container.AuthenticationError:
        print("4. One bit of the file flipped: rejected (tamper detected)")

    try:
        container.decrypt(blob, container.new_key())
        print("5. Wrong key: NOT detected")
    except container.AuthenticationError:
        print("5. Wrong key: rejected")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        show = lambda a: a if a.dtype == np.uint8 else (a / max(1, a.max()) * 255).astype(np.uint8)
        fig, ax = plt.subplots(1, 3, figsize=(12, 4.4))
        for a, (im, title) in zip(ax, ((img, "plain"), (cipher, "cipher (NCI)"), (out, "decrypted"))):
            a.imshow(show(im), cmap="gray" if im.ndim == 2 else None)
            a.set_title(title)
            a.axis("off")
        fig.tight_layout()
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_output.png")
        fig.savefig(path, dpi=110)
        print(f"\nSaved the picture: {path}")
    except ImportError:
        print("\n(Install matplotlib to also save demo_output.png)")


if __name__ == "__main__":
    main()
