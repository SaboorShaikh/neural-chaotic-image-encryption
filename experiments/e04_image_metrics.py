"""Statistical security metrics of the proposed scheme on USC-SIPI (14 colour), Kodak (24) and
BSDS500 test (200) images, with the baseline on USC-SIPI for comparison.

Variants of the proposed scheme are run without the SHAKE-256 layer (hybrid=False) so that the
numbers describe the neural-chaotic generator itself.
"""
import json, os, sys, time
import numpy as np
from baseline import pipeline as P, tssdd
from nci import cipher, container
from evaluation import images, metrics

KEY = bytes(range(32))


def stats(plain, ciph):
    r = dict(entropy=[metrics.entropy(ciph[..., k]) for k in range(3)],
             chi2_p=[metrics.chi_square(ciph[..., k]) for k in range(3)],
             corr=[metrics.correlation(ciph[..., k]) for k in range(3)],
             plain_entropy=[metrics.entropy(plain[..., k]) for k in range(3)],
             plain_corr=[metrics.correlation(plain[..., k]) for k in range(3)])
    return r


def proposed(img, model, rng):
    nonce = bytes(16)
    blob = container.encrypt(img, KEY, model, hybrid=False, nonce=nonce)
    c = container.cipher_view(blob)
    r = stats(img, c)
    # differential: one random bit of one pixel, same key and nonce (keystream changes through the SIV)
    j = img.copy(); y, x, ch = rng.integers(img.shape[0]), rng.integers(img.shape[1]), rng.integers(3)
    j[y, x, ch] ^= np.uint8(1 << rng.integers(8))
    c2 = container.cipher_view(container.encrypt(j, KEY, model, hybrid=False, nonce=nonce))
    r.update(npcr=[metrics.npcr(c[..., k], c2[..., k]) for k in range(3)], uaci=[metrics.uaci(c[..., k], c2[..., k]) for k in range(3)])
    # cipher diffusion alone: the same keystream for both images (SIV bypassed)
    ks = cipher.session_keystream(bytes(32), img.size, model, hybrid=False)
    a = cipher.encrypt_bytes(img.ravel(), ks)[:img.size].reshape(img.shape)    # drop the zero padding
    b = cipher.encrypt_bytes(j.ravel(), ks)[:img.size].reshape(img.shape)
    r.update(npcr_fixed=[metrics.npcr(a[..., k], b[..., k]) for k in range(3)], uaci_fixed=[metrics.uaci(a[..., k], b[..., k]) for k in range(3)])
    # key sensitivity: one master-key bit flipped
    bad = bytearray(KEY); bad[rng.integers(32)] ^= 1 << rng.integers(8)
    d, ok = container.decrypt(blob, bytes(bad), allow_damaged=True)
    r.update(wrong_key_rejected=not ok, wrong_key_npcr=metrics.npcr(d, img))
    assert (container.decrypt(blob, KEY) == img).all()
    return r


def baseline(img, net, rng):
    z = P.keystreams(net, P.random_key(rng), *img.shape[:2])
    c = tssdd.encrypt(img, *z)
    r = stats(img, c)
    j = img.copy(); y, x, ch = rng.integers(img.shape[0]), rng.integers(img.shape[1]), rng.integers(3)
    j[y, x, ch] ^= np.uint8(1 << rng.integers(8))
    c2 = tssdd.encrypt(j, *z)
    r.update(npcr_fixed=[metrics.npcr(c[..., k], c2[..., k]) for k in range(3)], uaci_fixed=[metrics.uaci(c[..., k], c2[..., k]) for k in range(3)])
    return r


def main(which):
    out = json.load(open("results/e04_image_metrics.json")) if os.path.exists("results/e04_image_metrics.json") else {}
    rng = np.random.default_rng(3)
    sets = {"sipi": images.sipi_all, "kodak": images.kodak, "bsds": lambda: images.bsds("test")}
    if which == "baseline":
        net = P.load_model()
        out["baseline/sipi"] = {n: baseline(im, net, rng) for n, im in images.sipi_all().items()}
    else:
        model, dset = which.split("/")
        t = time.time()
        out[which] = {n: proposed(im, model, rng) for n, im in sets[dset]().items()}
        print(which, len(out[which]), "images", round(time.time() - t), "s")
    json.dump(out, open("results/e04_image_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    for w in sys.argv[1:]:
        main(w)
