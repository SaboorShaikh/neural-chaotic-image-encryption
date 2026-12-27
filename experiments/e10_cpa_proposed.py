"""The chosen-plaintext attack of baseline/attack_cpa.py applied to the proposed scheme.

Three oracles on 256x256 colour images (secret image 4.1.05):
  baseline        TSSDD with one key for every query (the attack's target)
  proposed-fixed  the NCI cipher with its keystream forced to stay fixed (no SIV): worst case
  proposed        the full NCI container with one master key and even one fixed nonce
The attack is run unchanged; we report the fraction of secret bytes it recovers.
"""
import json, os, time
import numpy as np
from baseline import pipeline as P, tssdd, attack_cpa
from evaluation import images, metrics
from nci import cipher, container


def run(oracle, secret, h, w):
    t = time.time()
    ref, idx, q = attack_cpa.recover(oracle, h, w)
    g = attack_cpa.decrypt(oracle(secret), ref, idx)
    return dict(queries=int(q), recovered_bytes=float((g == secret).mean()), psnr=metrics.psnr(g, secret), seconds=time.time() - t)


def main():
    secret = images.sipi("4.1.05")
    h, w = secret.shape[:2]
    z = P.keystreams(P.load_model(), P.random_key(np.random.default_rng(7)), h, w)
    ks = cipher.session_keystream(os.urandom(32), secret.size, "light", hybrid=False)
    key = os.urandom(32)
    out = {
        "baseline": run(lambda p: tssdd.encrypt(p, *z), secret, h, w),
        "proposed-fixed": run(lambda p: cipher.encrypt_bytes(p.ravel(), ks).reshape(p.shape), secret, h, w),
        "proposed": run(lambda p: container.cipher_view(container.encrypt(p, key, "light", nonce=bytes(16))),
                        secret, h, w),
    }
    for k, v in out.items():
        print(k, v)
    json.dump(out, open("results/e10_cpa.json", "w"), indent=1)


if __name__ == "__main__":
    main()
