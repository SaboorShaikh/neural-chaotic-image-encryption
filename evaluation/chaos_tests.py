"""Chaos indicators for scalar signals: largest Lyapunov exponent, 0-1 test, permutation entropy,
sample entropy and correlation dimension."""
import math
import numpy as np
from scipy.spatial import cKDTree


def embed(x, m, tau):
    n = len(x) - (m - 1) * tau
    return np.stack([x[i * tau:i * tau + n] for i in range(m)], 1)


def lyapunov(advance, state, dims, dt, rounds=1500, every=16, burn=100, lsb=2.0 ** -24, delta=2.0 ** -12):
    """Largest Lyapunov exponent of an integer system (Benettin's method), nats per time unit.

    ``advance(s, perturbed)`` performs one step on the integer array ``s`` (7, lanes).  A second
    trajectory is kept at distance ``delta`` by rescaling the difference every ``every`` steps."""
    a = state.copy()
    b = a.copy()
    b[dims[0]] += int(delta / lsb)
    logs = []
    for r in range(rounds + burn):
        for _ in range(every):
            a, b = advance(a, False), advance(b, True)
        d = (b - a)[dims] * lsb
        n = np.linalg.norm(d, axis=0)
        n = np.where(n == 0, lsb, n)
        if r >= burn:
            logs.append(np.log(n / delta))
        b = a.copy()
        b[dims] += np.rint(d * (delta / n) / lsb).astype(np.int64)
    lam = np.mean(logs, 0) / (every * dt)
    return float(lam.mean()), float(lam.std() / math.sqrt(len(lam)))


def zero_one(x, step, n=3000, nc=100, seed=0):
    """0-1 test for chaos (Gottwald and Melbourne, 2009), regularised version; median K over c.
    The signal is subsampled by ``step`` because an oversampled flow biases the test to 0."""
    x = x[::step][:n]
    n = len(x)
    ncut = n // 10
    rng = np.random.default_rng(seed)
    t = np.arange(1, n + 1)
    lag = np.arange(1, ncut + 1)
    ks = []
    for c in rng.uniform(math.pi / 5, 4 * math.pi / 5, nc):
        p, q = np.cumsum(x * np.cos(c * t)), np.cumsum(x * np.sin(c * t))
        M = np.array([((p[l:l + n - ncut] - p[:n - ncut]) ** 2 + (q[l:l + n - ncut] - q[:n - ncut]) ** 2).mean() for l in lag])
        D = M - x.mean() ** 2 * (1 - np.cos(lag * c)) / (1 - math.cos(c))
        D = D - 1.1 * D.min() if D.min() < 0 else D
        ks.append(np.corrcoef(lag, D)[0, 1])
    return float(np.median(ks))


def permutation_entropy(x, m=5, tau=12):
    """Normalised permutation entropy (Bandt and Pompe, 2002)."""
    order = np.argsort(embed(x, m, tau), axis=1, kind="stable")
    code = (order * (m ** np.arange(m))).sum(1)
    p = np.unique(code, return_counts=True)[1] / len(code)
    return float(-(p * np.log(p)).sum() / math.log(math.factorial(m)))


def sample_entropy(x, step, m=2, r=0.2, n=5000):
    x = x[::step][:n]
    r = r * x.std()
    a = embed(x, m + 1, 1)
    b = a[:, :m]
    pairs = lambda e: cKDTree(e).count_neighbors(cKDTree(e), r, p=np.inf) - len(e)
    return float(-math.log(pairs(a) / pairs(b)))


def correlation_dimension(x, m=6, tau=12, n=20000, theiler=200):
    """Grassberger-Procaccia slope between the 0.1 % and 5 % quantiles of pair distances."""
    x = (x[:n] - x[:n].mean()) / x[:n].std()
    e = embed(x, m, tau)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(e), (2, 4_000_000))
    keep = np.abs(i - j) > theiler
    d = np.sort(np.linalg.norm(e[i[keep]] - e[j[keep]], axis=1))
    q = np.linspace(0.001, 0.05, 40)
    return float(np.polyfit(np.log(d[(q * len(d)).astype(int)]), np.log(q), 1)[0])


def all_tests(x, step=25):
    return dict(zero_one=zero_one(x, step), permutation_entropy=permutation_entropy(x),
                sample_entropy=sample_entropy(x, step), correlation_dimension=correlation_dimension(x))
