"""Cropping and noise on the ciphertext: detection (whole-image mode), damage confinement
(tiled mode) and the behaviour of the baseline for comparison."""
import json, os
import numpy as np
from baseline import pipeline as P, tssdd
from nci import container
from evaluation import images, metrics

KEY = bytes(range(32))


def attack(buf, kind, rng, start, stop):
    b = np.frombuffer(buf, np.uint8).copy()
    region = slice(start, stop)
    if kind == "crop 1/16":
        n = (stop - start) // 16
        a = start + (stop - start) // 2 - n // 2
        b[a:a + n] = 0
    elif kind == "single bit":
        b[rng.integers(start, stop)] ^= 1
    else:
        d = float(kind.split()[-1])
        pos = rng.integers(start, stop, int(d * (stop - start)) + 1)
        b[pos] = rng.choice(np.array([0, 255], np.uint8), len(pos))
    return b.tobytes()


def main():
    img = images.sipi("4.2.07")
    rng = np.random.default_rng(5)
    kinds = ["single bit", "crop 1/16", "salt-and-pepper 0.0005", "salt-and-pepper 0.005", "salt-and-pepper 0.05"]
    out = {}
    blob = container.encrypt(img, KEY, "light")
    start = 8 + len(container.parse(blob)[1]) + 48            # first ciphertext byte
    tiles = container.encrypt_tiles(img, KEY, 64)
    tstart = 8 + int.from_bytes(tiles[4:8], "little")
    z = P.keystreams(P.load_model(), P.random_key(rng), *img.shape[:2])
    cb = tssdd.encrypt(img, *z)
    for kind in kinds:
        bad = attack(blob, kind, rng, start, start + img.nbytes)
        try:
            container.decrypt(bad, KEY); detected = False
        except container.AuthenticationError:
            detected = True
        d, _ = container.decrypt(bad, KEY, allow_damaged=True)
        t_img, ok = container.decrypt_tiles(attack(tiles, kind, rng, tstart, len(tiles)), KEY)
        cbad = np.frombuffer(attack(cb.tobytes(), kind, rng, 0, cb.nbytes), np.uint8).reshape(cb.shape)
        bd = tssdd.decrypt(cbad, *z)
        out[kind] = dict(whole_detected=detected, whole_psnr=metrics.psnr(d, img),
                         tiles_authentic=float(ok.mean()), tiles_authentic_exact=bool((t_img[ok] == img[ok]).all()),
                         tiles_psnr=metrics.psnr(t_img, img),
                         baseline_psnr=metrics.psnr(bd, img), baseline_exact_pixels=float((bd == img).all(-1).mean()))
        print(kind, out[kind], flush=True)
    json.dump(out, open("results/e08_robustness.json", "w"), indent=1)


if __name__ == "__main__":
    main()
