"""Image-cipher statistics used in the paper."""
import numpy as np
from scipy.stats import chi2


def entropy(a):
    p = np.bincount(np.asarray(a, np.uint8).ravel(), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def correlation(ch):
    """Horizontal, vertical and diagonal correlation over all adjacent pairs of one channel."""
    a = ch.astype(np.float64)
    f = lambda u, v: float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
    return f(a[:, :-1], a[:, 1:]), f(a[:-1], a[1:]), f(a[:-1, :-1], a[1:, 1:])


def chi_square(a):
    """p-value of the uniform-histogram hypothesis."""
    c = np.bincount(np.asarray(a, np.uint8).ravel(), minlength=256)
    e = a.size / 256
    return float(chi2.sf(((c - e) ** 2 / e).sum(), 255))


def npcr(a, b):
    return float(100 * (a != b).mean())


def uaci(a, b, full=255):
    return float(100 * np.abs(a.astype(np.int64) - b.astype(np.int64)).mean() / full)


def psnr(a, b, full=255):
    m = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()
    return float("inf") if m == 0 else float(10 * np.log10(full ** 2 / m))
