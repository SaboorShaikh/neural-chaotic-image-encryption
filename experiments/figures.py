"""Figures of the paper (paper/figures/*.pdf).  Uses the trained models, the public images and
results/*.json; the learning-attack examples come from experiments/e05_learning_attack.py."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from baseline import pipeline as P, tssdd, attack_cpa
from nci import chaos, container
from nci.keystream import Generator
from evaluation import images

OUT = "paper/figures"
KEY = bytes(range(32))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "figure.dpi": 200})
TEAL, GREY, RED = "#0f766e", "#9ca3af", "#b91c1c"


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_signals():
    raw = np.random.default_rng(5).integers(0, 2 ** 32, (7, 1), dtype=np.uint32)
    s = chaos.seed_states(raw)
    for _ in range(3000):
        s = chaos.step(s)
    st = np.empty((6000, 7))
    for i in range(6000):
        s = chaos.step(s); st[i] = s[:, 0] / chaos.ONE
    g = Generator(KEY, "full", 1, warmup=3000)
    gs, gy = np.empty((6000, 7)), np.empty((6000, 3))
    for i in range(6000):
        gy[i] = g.advance()[:, 0] / 32768; gs[i] = g.s[:, 0] / chaos.ONE
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.75))
    ax[0].plot(st[:, 0], st[:, 2], lw=0.25, color=GREY); ax[0].set_title("Lorenz, $x$–$z$")
    ax[1].plot(st[:, 4], st[:, 6], lw=0.25, color=GREY); ax[1].set_title("Chen, $x'$–$z'$")
    ax[2].plot(gs[:, 0], gs[:, 2], lw=0.25, color=TEAL); ax[2].set_title("With LSTNet feedback")
    t = np.arange(1500) * 2 ** -7
    ax[3].plot(t, gy[:1500, 0], lw=0.5, color=TEAL, label="$y_0$ (network)")
    ax[3].plot(t, st[:1500, 0] / 25, lw=0.5, color=GREY, label="$x/25$ (Lorenz)")
    ax[3].set_title("Network output"); ax[3].set_xlabel("time"); ax[3].legend(frameon=False, fontsize=6, loc="lower right")
    for a in ax[:3]:
        a.set_xticks([]); a.set_yticks([])
    save(fig, "signals")


def fig_encryption():
    names = [("4.2.07", images.sipi("4.2.07")), ("kodak-23", images.kodak()["kodak-23"])]
    fig, ax = plt.subplots(2, 5, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15, 1.15]))
    for r, (n, im) in enumerate(names):
        blob = container.encrypt(im, KEY, "light", hybrid=False)
        c = container.cipher_view(blob)
        d = container.decrypt(blob, KEY)
        bad = bytearray(KEY); bad[0] ^= 1
        w, _ = container.decrypt(blob, bytes(bad), allow_damaged=True)
        for k, (a, t) in enumerate(((im, "plain image"), (c, "cipher image"), (d, "decrypted"))):
            ax[r, k].imshow(a); ax[r, k].set_title(t if r == 0 else "", fontsize=7.5); ax[r, k].axis("off")
        for k, (a, t) in enumerate(((im, "plain histogram"), (c, "cipher histogram"))):
            for ch, col in enumerate("rgb"):
                ax[r, 3 + k].hist(a[..., ch].ravel(), bins=256, range=(0, 256), color=col, alpha=0.45, histtype="stepfilled")
            ax[r, 3 + k].set_yticks([]); ax[r, 3 + k].set_xlim(0, 255)
            if r == 0:
                ax[r, 3 + k].set_title(t, fontsize=7.5)
        ax[r, 0].text(-0.08, 0.5, n, transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right")
    save(fig, "encryption")


def fig_cpa():
    img, secret = images.sipi("4.1.01"), images.sipi("4.1.05")
    h, w = img.shape[:2]
    z = P.keystreams(P.load_model(), P.random_key(np.random.default_rng(7)), h, w)
    oracle = lambda p: tssdd.encrypt(p, *z)
    ref, idx, q = attack_cpa.recover(oracle, h, w)
    c = oracle(secret)
    g = attack_cpa.decrypt(c, ref, idx)
    session = bytes(32)
    from nci import cipher
    ks = cipher.session_keystream(session, secret.size, "light", hybrid=False)
    o2 = lambda p: cipher.encrypt_bytes(p.ravel(), ks).reshape(p.shape)     # keystream reused, worst case
    ref2, idx2, _ = attack_cpa.recover(o2, h, w)
    g2 = attack_cpa.decrypt(o2(secret), ref2, idx2)
    chosen = ((np.arange(h * w) & 255).astype(np.uint8)).reshape(h, w)
    fig, ax = plt.subplots(1, 5, figsize=(7.2, 1.6))
    for a, (im, t) in zip(ax, ((secret, "secret image"), (c, "original: cipher"), (chosen, "a chosen image"),
                               (g, "recovered (original)"), (g2, "same attack on NCI"))):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None); a.set_title(t, fontsize=7); a.axis("off")
    save(fig, "cpa")


def fig_kpa():
    try:
        test = np.load("results/kpa_test.npy")
    except FileNotFoundError:
        return
    rows = [("plain (test)", test)] + [(t, np.load(f"results/kpa_{n}.npy")) for n, t in
                                       (("baseline", "attack on the original scheme"), ("proposed-fixed", "attack on NCI, fixed keystream"),
                                        ("proposed", "attack on NCI (SIV)"), ("prior", "no ciphertext (majority guess)"))
                                       if os.path.exists(f"results/kpa_{n}.npy")]
    fig, ax = plt.subplots(len(rows), 1, figsize=(7.2, 0.62 * len(rows)))
    for a, (t, x) in zip(ax, rows):
        a.imshow(np.concatenate(list(np.pad(x[:24], ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=255)), 1), interpolation="nearest")
        a.set_title(t, loc="left", fontsize=7, pad=2); a.axis("off")
    save(fig, "kpa")


def fig_correlation():
    im = images.sipi("4.2.07")
    c = container.cipher_view(container.encrypt(im, KEY, "light", hybrid=False))
    rng = np.random.default_rng(0)
    y, x = rng.integers(0, 511, 3000), rng.integers(0, 511, 3000)
    fig, ax = plt.subplots(1, 6, figsize=(7.2, 1.3))
    for k, (dy, dx, nm) in enumerate(((0, 1, "horizontal"), (1, 0, "vertical"), (1, 1, "diagonal"))):
        for j, (a, col) in enumerate(((im, GREY), (c, TEAL))):
            ax[2 * k + j].scatter(a[y, x, 0], a[y + dy, x + dx, 0], s=0.2, color=col, rasterized=True)
            ax[2 * k + j].set_title(f"{'plain' if j == 0 else 'cipher'}, {nm}", fontsize=6.5)
            ax[2 * k + j].set_xticks([]); ax[2 * k + j].set_yticks([])
    save(fig, "correlation")


def fig_robust():
    im = images.sipi("4.2.07")
    tiles = container.encrypt_tiles(im, KEY, 64)
    st = 8 + int.from_bytes(tiles[4:8], "little")
    b = bytearray(tiles); n = (len(b) - st) // 16; a = st + (len(b) - st) // 2 - n // 2
    b[a:a + n] = bytes(n)
    t_img, ok = container.decrypt_tiles(bytes(b), KEY)
    blob = container.encrypt(im, KEY, "light")
    s0 = 8 + len(container.parse(blob)[1]) + 48
    bb = bytearray(blob); n2 = im.nbytes // 16; a2 = s0 + im.nbytes // 2 - n2 // 2
    bb[a2:a2 + n2] = bytes(n2)
    d, good = container.decrypt(bytes(bb), KEY, allow_damaged=True)
    fig, ax = plt.subplots(1, 3, figsize=(4.6, 1.85))
    ax[0].imshow(d); ax[0].set_title("whole image: rejected\n(best-effort view)" if not good else "accepted", fontsize=7)
    ax[1].imshow(t_img); ax[1].set_title("tiled mode:\nauthentic tiles", fontsize=7)
    ax[2].imshow(ok, cmap="gray", vmin=0, vmax=1); ax[2].set_title(f"authentic area\n{100 * ok.mean():.1f} %", fontsize=7)
    for x in ax:
        x.axis("off")
    save(fig, "robust")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figs = (fig_signals, fig_encryption, fig_cpa, fig_kpa, fig_correlation, fig_robust)
    for f in figs:
        if len(sys.argv) == 1 or f.__name__[4:] in sys.argv[1:]:
            f(); print(f.__name__, flush=True)
