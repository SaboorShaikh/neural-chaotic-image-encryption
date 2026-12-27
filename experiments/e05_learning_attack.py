"""Known-plaintext learning attack (the "deep-learning attack test" promised as future work).

The attacker sees pairs (plain patch, cipher patch) produced under one fixed key and trains a
network to map cipher -> plain.  8x8 colour patches from BSDS500 (train+val for training, test
for evaluation).  Three targets:

  baseline        TSSDD of Zhou et al. with a fixed keystream (key reused for every patch)
  proposed-fixed  the proposed cipher with its keystream forced to stay fixed (no SIV): worst case
  proposed        the full scheme: the keystream is derived from the patch (SIV), same master key

``prior`` is the best guess without the ciphertext (each bit set to its training majority, the
optimum of a network fed with zeros); any gain over it comes from the ciphertext.
"""
import json, os, sys, time
import numpy as np
import torch
from torch import nn
from baseline import pipeline as P, tssdd
from nci import cipher, container
from evaluation import images, metrics

S = 8
N_TRAIN, N_TEST = int(os.environ.get("NCI_KPA_TRAIN", 400000)), 20000


def patches(split, n, seed):
    ims = list(images.bsds(split).values())
    if split == "train":
        ims += list(images.bsds("val").values())
    rng = np.random.default_rng(seed)
    out = np.empty((n, S, S, 3), np.uint8)
    for i in range(n):
        im = ims[rng.integers(len(ims))]
        r, c = rng.integers(0, im.shape[0] - S), rng.integers(0, im.shape[1] - S)
        out[i] = im[r:r + S, c:c + S]
    return out


def targets():
    rng = np.random.default_rng(11)
    z, q, m = P.keystreams(P.load_model(), P.random_key(rng), S, S)
    ks = cipher.session_keystream(os.urandom(32), S * S * 3, "light", hybrid=False)
    key = os.urandom(32)
    nonce = bytes(16)                                   # even a fixed nonce does not help the attacker
    return {
        "baseline": lambda p: tssdd.encrypt(p, z, q, m),
        "proposed-fixed": lambda p: cipher.encrypt_bytes(p.ravel(), ks).reshape(p.shape),
        "proposed": "many",
    }


def encrypt_all(enc, data, key=os.urandom(32)):
    if enc != "many":
        return np.stack([enc(p) for p in data])
    out = []
    for i in range(0, len(data), 4000):                 # SIV: every patch gets its own keystream
        out += [container.cipher_view(b) for b in container.encrypt_many(list(data[i:i + 4000]), key, "light",
                                                                           nonces=[bytes(16)] * len(data[i:i + 4000]), lanes=8)]
    return np.stack(out)


def bits(a):
    """0/1 bits as uint8 (converted to float one batch at a time to save memory)."""
    return torch.from_numpy(np.unpackbits(a.reshape(len(a), -1), axis=1))


def attack(name, enc, train, test, epochs=4):
    torch.manual_seed(0)
    t0 = time.time()
    C, Ct = encrypt_all(enc, train), encrypt_all(enc, test)
    enc_time = time.time() - t0
    X, Y, Xt, Yt = bits(C), bits(train), bits(Ct), bits(test)
    d = X.shape[1]
    net = nn.Sequential(nn.Linear(d, 4096), nn.ReLU(), nn.Linear(4096, d))      # 2 hidden units per output bit
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    steps = epochs * len(X) // 256
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss()
    k = 0
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X) - 255, 256):
            j = perm[i:i + 256]
            loss = lossf(net(X[j].float()), Y[j].float())
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); k += 1
        print(name, ep, round(loss.item(), 4), flush=True)
    with torch.no_grad():
        prob = torch.sigmoid(torch.cat([net(Xt[i:i + 4096].float()) for i in range(0, len(Xt), 4096)]))
    hard = np.packbits((prob > 0.5).numpy().astype(np.uint8), axis=1).reshape(test.shape)
    w = (2.0 ** np.arange(7, -1, -1))[None, None]                       # expected value per byte
    soft = (prob.numpy().reshape(len(test), -1, 8) * w).sum(-1).reshape(test.shape)
    res = dict(bit_accuracy=float(((prob > 0.5) == Yt.bool()).float().mean()),
               byte_accuracy=float((hard == test).mean()),
               psnr_hard=metrics.psnr(hard, test), psnr_soft=metrics.psnr(np.clip(np.rint(soft), 0, 255), test),
               train_loss=float(loss.item()), seconds=time.time() - t0, encrypt_seconds=enc_time)
    np.save(f"results/kpa_{name}.npy", hard[:64])                                  # hard bit decisions (figure)
    return res


def prior_only(train, test):
    """Best prediction without looking at the cipher: each bit set to its training majority
    (this is the optimum a network fed with zeros can reach, computed in closed form)."""
    p = torch.from_numpy(np.unpackbits(train.reshape(len(train), -1), axis=1).mean(0, dtype=np.float64))
    Yt = bits(test)
    hard_bits = (p > 0.5).numpy().astype(np.uint8)
    hard = np.broadcast_to(np.packbits(hard_bits).reshape(test.shape[1:]), test.shape)
    soft = (p.numpy().reshape(-1, 8) * 2.0 ** np.arange(7, -1, -1)).sum(-1).reshape(test.shape[1:])
    soft = np.broadcast_to(np.clip(np.rint(soft), 0, 255).astype(np.uint8), test.shape)
    res = dict(bit_accuracy=float((Yt == torch.from_numpy(hard_bits)[None]).float().mean()),
               byte_accuracy=float((hard == test).mean()),
               psnr_hard=metrics.psnr(np.ascontiguousarray(hard), test), psnr_soft=metrics.psnr(np.ascontiguousarray(soft), test))
    np.save("results/kpa_prior.npy", np.ascontiguousarray(hard[:64]))
    return res


def main():
    torch.set_num_threads(2)
    train, test = patches("train", N_TRAIN, 1), patches("test", N_TEST, 2)
    np.save("results/kpa_test.npy", test[:64])
    out = json.load(open("results/e05_learning_attack.json")) if os.path.exists("results/e05_learning_attack.json") else {}
    T = targets()
    todo = sys.argv[1:] or ["prior", "baseline", "proposed-fixed", "proposed"]
    for name in todo:
        if name == "prior":
            out["prior"] = prior_only(train, test)
        else:
            out[name] = attack(name, T[name], train, test)
        print(name, out[name], flush=True)
        out["setup"] = dict(patch=S, train=len(train), test=len(test), network="MLP 1536-4096-1536, ReLU, BCE, Adam (one-cycle, lr 1e-3), batch 256, 4 epochs")
        json.dump(out, open("results/e05_learning_attack.json", "w"), indent=1)


if __name__ == "__main__":
    main()
