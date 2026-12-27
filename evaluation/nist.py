"""The 15 tests of NIST SP 800-22 Rev. 1a, written from the specification and accelerated with Numba.

``run(bits)`` returns {test name: list of p-values} for one 0/1 sequence (n = 1e6 recommended).
``assess(data, sequences, n)`` applies the suite to many sequences and evaluates the proportion of
passing sequences and the uniformity of the p-values (Section 4.2 of the standard).
``tests/test_nist.py`` checks every test against Appendix B of the standard.
Parameters follow Appendix B: M = 128, m = 9 templates, M = 500 linear complexity, m = 16 serial,
m = 10 approximate entropy.
"""
import math
import numpy as np
from numba import njit
from scipy.special import gammaincc, erfc, ndtr

ALPHA = 0.01


def frequency(b):
    n = len(b)
    return [float(erfc(abs(2.0 * int(b.sum()) - n) / math.sqrt(2 * n)))]


def block_frequency(b, m=128):
    k = len(b) // m
    pi = b[:k * m].reshape(k, m).mean(1)
    return [float(gammaincc(k / 2, 4 * m * ((pi - 0.5) ** 2).sum() / 2))]


def runs(b):
    n = len(b)
    pi = b.mean()
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        return [0.0]
    v = 1 + int((b[1:] != b[:-1]).sum())
    return [float(erfc(abs(v - 2 * n * pi * (1 - pi)) / (2 * math.sqrt(2 * n) * pi * (1 - pi))))]


@njit(cache=True)
def _longest(b, m):
    k = len(b) // m
    out = np.zeros(k, np.int64)
    for i in range(k):
        r = 0
        best = 0
        for j in range(i * m, (i + 1) * m):
            r = r + 1 if b[j] else 0
            if r > best:
                best = r
        out[i] = best
    return out


def longest_run(b):
    n = len(b)
    if n < 6272:
        m, lo, hi, pi = 8, 1, 4, [0.2148, 0.3672, 0.2305, 0.1875]
    elif n < 750000:
        m, lo, hi, pi = 128, 4, 9, [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    else:
        m, lo, hi, pi = 10000, 10, 16, [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    v = np.bincount(np.clip(_longest(b, m), lo, hi) - lo, minlength=len(pi))
    e = v.sum() * np.array(pi)
    return [float(gammaincc((len(pi) - 1) / 2, ((v - e) ** 2 / e).sum() / 2))]


@njit(cache=True)
def _ranks(b):
    k = len(b) // 1024
    out = np.zeros(33, np.int64)
    rows = np.zeros(32, np.uint64)
    for i in range(k):
        for r in range(32):
            v = np.uint64(0)
            for c in range(32):
                v = (v << np.uint64(1)) | np.uint64(b[i * 1024 + r * 32 + c])
            rows[r] = v
        rank = 0
        for c in range(31, -1, -1):
            bit = np.uint64(1) << np.uint64(c)
            p = -1
            for r in range(rank, 32):
                if rows[r] & bit:
                    p = r
                    break
            if p < 0:
                continue
            t = rows[rank]
            rows[rank] = rows[p]
            rows[p] = t
            for r in range(32):
                if r != rank and (rows[r] & bit):
                    rows[r] ^= rows[rank]
            rank += 1
        out[rank] += 1
    return out


def rank(b):
    c = _ranks(b)
    k = c.sum()
    def prob(r):
        v = 2.0 ** (r * 64 - r * r - 1024)
        for i in range(r):
            v *= (1 - 2.0 ** (i - 32)) ** 2 / (1 - 2.0 ** (i - r))
        return v
    p32, p31 = prob(32), prob(31)
    obs = np.array([c[32], c[31], k - c[32] - c[31]])
    e = k * np.array([p32, p31, 1 - p32 - p31])
    return [float(math.exp(-((obs - e) ** 2 / e).sum() / 2))]


def dft(b):
    n = len(b)
    m = np.abs(np.fft.fft(2.0 * b - 1))[: n // 2]
    n1 = int((m < math.sqrt(math.log(1 / 0.05) * n)).sum())
    d = (n1 - 0.95 * n / 2) / math.sqrt(n * 0.95 * 0.05 / 4)
    return [float(erfc(abs(d) / math.sqrt(2)))]


def templates(m=9):
    """Aperiodic templates of length m, in increasing order (148 for m = 9)."""
    out = []
    for v in range(2 ** m):
        s = format(v, f"0{m}b")
        if all(s[k:] != s[:m - k] for k in range(1, m)):
            out.append(v)
    return out


@njit(cache=True)
def _nonoverlap(b, tmpl, m, blocks):
    size = len(b) // blocks
    lut = np.full(1 << m, -1, np.int64)
    for i in range(len(tmpl)):
        lut[tmpl[i]] = i
    w = np.zeros((len(tmpl), blocks), np.int64)
    nxt = np.zeros(len(tmpl), np.int64)
    mask = (1 << m) - 1
    for j in range(blocks):
        nxt[:] = 0
        v = 0
        for i in range(size):
            v = ((v << 1) | b[j * size + i]) & mask
            if i >= m - 1:
                t = lut[v]
                if t >= 0 and i - m + 1 >= nxt[t]:
                    w[t, j] += 1
                    nxt[t] = i + 1
    return w


def non_overlapping(b, m=9, blocks=8):
    size = len(b) // blocks
    w = _nonoverlap(b, np.array(templates(m), np.int64), m, blocks)
    mu = (size - m + 1) / 2 ** m
    var = size * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    return [float(p) for p in gammaincc(blocks / 2, ((w - mu) ** 2 / var).sum(1) / 2)]


@njit(cache=True)
def _overlap(b, m, size):
    k = len(b) // size
    v = np.zeros(6, np.int64)
    for i in range(k):
        c = 0
        r = 0
        for j in range(size):
            r = r + 1 if b[i * size + j] else 0
            if r >= m:
                c += 1
        v[min(c, 5)] += 1
    return v


def _overlap_prob(u, eta):
    if u == 0:
        return math.exp(-eta)
    return sum(math.exp(-eta - u * math.log(2) + l * math.log(eta) - math.lgamma(l + 1) + math.lgamma(u)
                        - math.lgamma(l) - math.lgamma(u - l + 1)) for l in range(1, u + 1))


def overlapping(b, m=9, size=1032):
    v = _overlap(b, m, size)
    eta = (size - m + 1) / 2 ** m / 2
    pi = [_overlap_prob(u, eta) for u in range(5)]
    e = v.sum() * np.array(pi + [1 - sum(pi)])
    return [float(gammaincc(2.5, ((v - e) ** 2 / e).sum() / 2))]


@njit(cache=True)
def _universal(b, L, Q, K):
    T = np.zeros(1 << L, np.int64)
    s = 0.0
    for i in range(Q + K):
        v = 0
        for j in range(L):
            v = (v << 1) | b[i * L + j]
        if i >= Q:
            s += math.log(i + 1 - T[v]) / math.log(2.0)
        T[v] = i + 1
    return s / K


def universal(b):
    n = len(b)
    L = 5
    for lim, l in ((387840, 6), (904960, 7), (2068480, 8), (4654080, 9), (10342400, 10)):
        if n >= lim:
            L = l
    ev = {5: (4.2534266, 2.705), 6: (5.2177052, 2.954), 7: (6.1962507, 3.125), 8: (7.1836656, 3.238),
          9: (8.1764248, 3.311), 10: (9.1723243, 3.356)}[L]
    Q = 10 * 2 ** L
    K = n // L - Q
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    return [float(erfc(abs(_universal(b, L, Q, K) - ev[0]) / (math.sqrt(2) * c * math.sqrt(ev[1] / K))))]


@njit(cache=True)
def _bm(b, m):
    k = len(b) // m
    out = np.zeros(k, np.int64)
    c = np.zeros(m, np.uint8)
    d = np.zeros(m, np.uint8)
    t = np.zeros(m, np.uint8)
    for q in range(k):
        c[:] = 0
        d[:] = 0
        c[0] = 1
        d[0] = 1
        L = 0
        mm = -1
        o = q * m
        for n in range(m):
            x = b[o + n]
            for i in range(1, L + 1):
                x ^= c[i] & b[o + n - i]
            if x:
                t[:] = c
                for i in range(m - (n - mm)):
                    c[i + n - mm] ^= d[i]
                if 2 * L <= n:
                    L = n + 1 - L
                    mm = n
                    d[:] = t
        out[q] = L
    return out


def linear_complexity(b, m=500):
    # pi_0 = 0.01047 is the value hard-coded in the NIST reference implementation (exactly 0.010417);
    # it is kept so that the P-values of Appendix B are reproduced.
    L = _bm(b, m)
    mu = m / 2 + (9 + (-1) ** (m + 1)) / 36 - (m / 3 + 2 / 9) / 2 ** m
    T = (-1) ** m * (L - mu) + 2 / 9
    v = np.histogram(T, [-np.inf, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, np.inf])[0]
    e = len(L) * np.array([0.01047, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833])
    return [float(gammaincc(3, ((v - e) ** 2 / e).sum() / 2))]


def _counts(b, m):
    n = len(b)
    e = np.concatenate([b, b[: m - 1]]).astype(np.int64)
    v = np.zeros(n, np.int64)
    for i in range(m):
        v = (v << 1) | e[i:i + n]
    return np.bincount(v, minlength=2 ** m)


def serial(b, m=16):
    n = len(b)
    def psi(k):
        return 0.0 if k <= 0 else 2.0 ** k / n * float((_counts(b, k).astype(np.float64) ** 2).sum()) - n
    p0, p1, p2 = psi(m), psi(m - 1), psi(m - 2)
    return [float(gammaincc(2 ** (m - 2), (p0 - p1) / 2)), float(gammaincc(2 ** (m - 3), (p0 - 2 * p1 + p2) / 2))]


def approximate_entropy(b, m=10):
    n = len(b)
    def phi(k):
        c = _counts(b, k)
        c = c[c > 0] / n
        return float((c * np.log(c)).sum())
    return [float(gammaincc(2 ** (m - 1), n * (math.log(2) - (phi(m) - phi(m + 1)))))]


def cumulative_sums(b):
    n = len(b)
    x = 2 * b.astype(np.int64) - 1
    out = []
    for s in (np.cumsum(x), np.cumsum(x[::-1])):
        z = int(np.abs(s).max())
        r = math.sqrt(n)
        k1 = np.arange(math.floor((-n / z + 1) / 4), math.floor((n / z - 1) / 4) + 1)
        k2 = np.arange(math.floor((-n / z - 3) / 4), math.floor((n / z - 1) / 4) + 1)
        p = 1 - (ndtr((4 * k1 + 1) * z / r) - ndtr((4 * k1 - 1) * z / r)).sum() \
            + (ndtr((4 * k2 + 3) * z / r) - ndtr((4 * k2 + 1) * z / r)).sum()
        out.append(float(p))
    return out


def _walk(b):
    s = np.concatenate([[0], np.cumsum(2 * b.astype(np.int64) - 1), [0]])
    zero = np.flatnonzero(s == 0)
    return s, zero, len(zero) - 1


def random_excursions(b):
    """p-values for x = -4..-1, 1..4 (empty if the walk has too few cycles)."""
    s, zero, J = _walk(b)
    if J < max(0.005 * math.sqrt(len(b)), 500):
        return []
    cyc = np.searchsorted(zero, np.arange(len(s)), "right") - 1
    out = []
    for x in (-4, -3, -2, -1, 1, 2, 3, 4):
        c = np.bincount(cyc[s == x], minlength=J + 1)[:J]
        v = np.bincount(np.minimum(c, 5), minlength=6)
        a = 1 - 1 / (2 * abs(x))
        pi = np.array([a] + [a ** (k - 1) / (4 * x * x) for k in range(1, 5)] + [a ** 4 / (2 * abs(x))])
        out.append(float(gammaincc(2.5, ((v - J * pi) ** 2 / (J * pi)).sum() / 2)))
    return out


def random_excursions_variant(b):
    """p-values for x = -9..-1, 1..9 (empty if the walk has too few cycles)."""
    s, _, J = _walk(b)
    if J < max(0.005 * math.sqrt(len(b)), 500):
        return []
    return [float(erfc(abs(int((s == x).sum()) - J) / math.sqrt(2 * J * (4 * abs(x) - 2))))
            for x in list(range(-9, 0)) + list(range(1, 10))]


TESTS = {
    "Frequency": frequency, "Block frequency": block_frequency, "Cumulative sums": cumulative_sums,
    "Runs": runs, "Longest run of ones": longest_run, "Binary matrix rank": rank, "Spectral (DFT)": dft,
    "Non-overlapping template": non_overlapping, "Overlapping template": overlapping,
    "Universal": universal, "Approximate entropy": approximate_entropy,
    "Random excursions": random_excursions, "Random excursions variant": random_excursions_variant,
    "Serial": serial, "Linear complexity": linear_complexity,
}


def run(b):
    b = np.ascontiguousarray(b, np.uint8)
    return {k: f(b) for k, f in TESTS.items()}


def _one(chunk):
    return run(np.unpackbits(chunk))


def assess(data, sequences=100, n=1_000_000, workers=2):
    """Apply the suite to ``sequences`` consecutive n-bit sequences of the byte array ``data``.

    For each test (and each member of a family such as the 148 templates) the number of passing
    sequences is compared with the acceptance threshold of Section 4.2.1 and the p-values are
    checked for uniformity (Section 4.2.2, threshold 1e-4)."""
    from multiprocessing import Pool
    size = n // 8
    parts = [data[i * size:(i + 1) * size] for i in range(sequences)]
    with Pool(workers) as p:
        res = p.map(_one, parts, chunksize=1)
    rows = {}
    for name in TESTS:
        P = np.array([r[name] for r in res if r[name]])          # sequences x members
        s = len(P)
        p_hat = 1 - ALPHA
        need = s * (p_hat - 3 * math.sqrt(p_hat * ALPHA / s))
        passed = (P >= ALPHA).sum(0)
        F = np.stack([np.histogram(P[:, j], np.linspace(0, 1, 11))[0] for j in range(P.shape[1])])
        uni = gammaincc(4.5, ((F - s / 10) ** 2 / (s / 10)).sum(1) / 2)
        rows[name] = dict(sequences=s, members=int(P.shape[1]), threshold=need, min_passed=int(passed.min()),
                          proportion=float((P >= ALPHA).mean()), members_below=int((passed < need).sum()),
                          min_uniformity=float(uni.min()), members_nonuniform=int((uni < 1e-4).sum()))
    return rows
