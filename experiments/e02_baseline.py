"""Behaviour of the original scheme (baseline/), re-implemented from Zhou et al. (2025).

Measures: losslessness, portability of the float keystream, differential behaviour under a fixed
key, key sensitivity, the chosen-plaintext attack of baseline/attack_cpa.py, and speed.
"""
import json, time
import numpy as np
import torch
from baseline import pipeline as P, tssdd, attack_cpa
from baseline.chaos import trajectories
from evaluation import images, metrics


def keystream_variant(net, key, h, w, batch=65536, dtype=torch.float32):
    """Same key, different but equally valid evaluation of the float network."""
    n = 8 * h * w
    st = trajectories(key, n + 3)
    x, _ = P.windows(st)
    m = net.to(dtype)
    with torch.no_grad():
        a = torch.cat([m(torch.from_numpy(x[i:i + batch]).to(dtype)) for i in range(0, n, batch)]).double().numpy()
    net.to(torch.float32)
    return tssdd.standardise(a, st[3:n + 3, :3], h * w)


def main():
    net = P.load_model()
    rng = np.random.default_rng(7)
    out = {}
    img = images.sipi("4.1.01")
    h, w = img.shape[:2]

    # 1. losslessness
    wrong = []
    for name in ("4.1.01", "4.1.03", "4.1.05", "4.1.07"):
        im = images.sipi(name)
        for _ in range(5):
            z, q, m = P.keystreams(net, P.random_key(rng), *im.shape[:2])
            wrong.append(int(np.unpackbits(tssdd.decrypt(tssdd.encrypt(im, z, q, m), z, q, m) ^ im).sum()))
    out["lossless"] = dict(trials=len(wrong), wrong_bits=wrong, images_with_errors=int(np.count_nonzero(wrong)),
                           mean_wrong_bits=float(np.mean(wrong)))
    print("lossless", out["lossless"])

    # 2. portability: decrypt with the keystream of another valid evaluation of the same network
    key = P.random_key(rng)
    ref = keystream_variant(net, key, h, w)
    c = tssdd.encrypt(img, *ref)
    port = {}
    for name, kw in (("batch of 4096", dict(batch=4096)), ("batch of 333", dict(batch=333)),
                     ("one sample at a time", dict(batch=1)), ("float64", dict(dtype=torch.float64))):
        z = keystream_variant(net, key, h, w, **kw)
        d = tssdd.decrypt(c, *z)
        port[name] = dict(z_bytes_changed=float((z[0] != ref[0]).mean()), pixels_correct=float((d == img).all(-1).mean()),
                          psnr=metrics.psnr(d, img))
        print("portability", name, port[name])
    out["portability"] = port

    # 3. one-pixel changes under one fixed key
    z, q, m = ref
    rows = []
    for _ in range(300):
        j = img.copy()
        r = rng.integers(0, h), rng.integers(0, w)
        j[r] ^= np.uint8(1 << rng.integers(8))
        c2 = tssdd.encrypt(j, z, q, m)
        rows.append([metrics.npcr(c, c2), metrics.uaci(c, c2)])
    r = np.array(rows)
    out["fixed_key_differential"] = dict(changes=300, npcr_mean=float(r[:, 0].mean()), npcr_min=float(r[:, 0].min()),
                                         npcr_max=float(r[:, 0].max()), uaci_mean=float(r[:, 1].mean()),
                                         below_99=int((r[:, 0] < 99).sum()))
    z2 = P.keystreams(net, P.random_key(rng), h, w)
    out["fresh_key_npcr"] = dict(npcr=metrics.npcr(c, tssdd.encrypt(img, *z2)), uaci=metrics.uaci(c, tssdd.encrypt(img, *z2)))
    print("differential", out["fixed_key_differential"], out["fresh_key_npcr"])

    # 4. key sensitivity: change one initial value by 1e-14 (the claimed key precision)
    sens = []
    for k in range(7):
        k2 = key.copy()
        k2[k] += 1e-14 * max(1, abs(k2[k]))
        zz = keystream_variant(net, k2, h, w)
        diff = np.flatnonzero((zz[0] != ref[0]).any(1))
        d = tssdd.decrypt(c, *zz)
        sens.append(dict(component=k, first_changed_position=int(diff[0]) if len(diff) else None,
                         z_bytes_changed=float((zz[0] != ref[0]).mean()), pixels_correct=float((d == img).all(-1).mean())))
        print("sensitivity", sens[-1])
    out["key_sensitivity"] = sens

    # 5. chosen-plaintext attack (keystream reused, as when the same key encrypts two images)
    secret = images.sipi("4.1.05")
    oracle = lambda p: tssdd.encrypt(p, z, q, m)
    t = time.time()
    refc, idx, nq = attack_cpa.recover(oracle, h, w)
    g = attack_cpa.decrypt(oracle(secret), refc, idx)
    out["cpa"] = dict(queries=nq, pixels_recovered=float((g == secret).all(-1).mean()),
                      bytes_recovered=float((g == secret).mean()), psnr=metrics.psnr(g, secret), seconds=time.time() - t)
    big = images.sipi("4.2.03")
    zb = P.keystreams(net, P.random_key(rng), *big.shape[:2])
    refb, idxb, nqb = attack_cpa.recover(lambda p: tssdd.encrypt(p, *zb), *big.shape[:2])
    gb = attack_cpa.decrypt(tssdd.encrypt(images.sipi("4.2.05"), *zb), refb, idxb)
    out["cpa_512"] = dict(queries=nqb, bytes_recovered=float((gb == images.sipi("4.2.05")).mean()))
    print("cpa", out["cpa"], out["cpa_512"])

    # 6. Z-sequence statistics of Eq. (3)
    out["z_uniformity_p"] = [metrics.chi_square(z[:, k]) for k in range(3)]

    # 7. speed (keystream, encryption, decryption)
    sp = {}
    for name in ("4.1.01", "4.2.03"):
        im = images.sipi(name)
        t0 = time.time(); zz = P.keystreams(net, P.random_key(rng), *im.shape[:2]); t1 = time.time()
        cc = tssdd.encrypt(im, *zz); t2 = time.time(); tssdd.decrypt(cc, *zz); t3 = time.time()
        sp["x".join(map(str, im.shape[:2]))] = dict(keystream=t1 - t0, encrypt=t2 - t1, decrypt=t3 - t2)
    out["speed"] = sp
    print("speed", sp)
    json.dump(out, open("results/e02_baseline.json", "w"), indent=1)


if __name__ == "__main__":
    main()
