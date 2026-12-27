"""Hyperchaotic Lorenz and Chen systems in pure 64-bit integer arithmetic.

States are signed Q24 numbers (value = integer / 2**24).  Products are floor-shifted, never
rounded by the FPU, so every platform with two's-complement int64 produces the same trajectory.
All functions work on arrays of independent lanes: a state has shape (7, lanes) and holds
x, y, z, w of the Lorenz system followed by x', y', z' of the Chen system.
"""
import numpy as np

F = 24
ONE = 1 << F
B_LOR = (8 * ONE) // 3                 # b = 8/3
SIXTH_LOR = (1 << 30) // (6 * 128)     # h/6 in Q30, h = 2**-7 (Lorenz)
SIXTH_CHE = (1 << 30) // (6 * 256)     # h/6 in Q30, h = 2**-8 (Chen)
# Saturation limits, wide enough never to act on the attractors but tight enough to prove that
# no intermediate product can leave the int64 range (tests/test_core.py checks this bound).
LIM = np.array([64, 64, 64, 512, 64, 64, 96], np.int64)[:, None] * ONE


def _lorenz(x, y, z, w):
    return (10 * (y - x) + w,
            28 * x - y - ((x * z) >> F),
            ((x * y) >> F) - ((B_LOR * z) >> F),
            -((y * z) >> F) - w)


def _chen(x, y, z):
    return (35 * (y - x),
            -7 * x - ((x * z) >> F) + 28 * y,
            ((x * y) >> F) - 3 * z)


def _rk4(f, s, sh, sixth):
    k1 = f(*s)
    k2 = f(*[a + (k >> (sh + 1)) for a, k in zip(s, k1)])
    k3 = f(*[a + (k >> (sh + 1)) for a, k in zip(s, k2)])
    k4 = f(*[a + (k >> sh) for a, k in zip(s, k3)])
    return [a + (((p + 2 * q + 2 * r + t) * sixth) >> 30)
            for a, p, q, r, t in zip(s, k1, k2, k3, k4)]


def step(s):
    """One RK4 step of both systems for every lane; ``s`` is (7, lanes) int64."""
    new = np.stack(_rk4(_lorenz, list(s[:4]), 7, SIXTH_LOR) + _rk4(_chen, list(s[4:]), 8, SIXTH_CHE))
    return np.clip(new, -LIM, LIM)


def seed_states(raw):
    """Map uint32 words (7, lanes) to initial states close to the attractors."""
    v = raw.astype(np.uint32).view(np.int32).astype(np.int64)
    s = v >> 3                                   # +-16
    s[3] = v[3] >> 1                             # w: +-64
    s[2] += 24 * ONE                             # z: 8..40
    s[6] += 24 * ONE
    return s


# Quantised network inputs: x, y, z, x', y', z' as integers in [-511, 511] (1/16 per unit)
INPUTS = (0, 1, 2, 4, 5, 6)
OFFSET = np.array([0, 0, 25, 0, 0, 25], np.int64)[:, None] * ONE


def network_inputs(s):
    return np.clip((s[list(INPUTS)] - OFFSET) >> 20, -511, 511)


def worst_case_bits():
    """Bits needed by the largest intermediate value of one RK4 step, by interval arithmetic on
    the saturation limits.  Must stay below 63 (checked by the tests)."""
    big = [0.0]

    def lor(v):
        x, y, z, w = v
        big[0] = max(big[0], x * z, x * y, y * z, (8 / 3) * z)
        return (10 * (x + y) + w, 28 * x + y + x * z, x * y + (8 / 3) * z, y * z + w)

    def che(v):
        x, y, z = v
        big[0] = max(big[0], x * z, x * y)
        return (35 * (x + y), 7 * x + x * z + 28 * y, x * y + 3 * z)

    acc = 0.0
    lim = [float(v) for v in LIM.ravel() / ONE]
    for f, v, sh, six in ((lor, lim[:4], 7, SIXTH_LOR), (che, lim[4:], 8, SIXTH_CHE)):
        k1 = f(v)
        k2 = f([a + k / 2 ** (sh + 1) for a, k in zip(v, k1)])
        k3 = f([a + k / 2 ** (sh + 1) for a, k in zip(v, k2)])
        k4 = f([a + k / 2 ** sh for a, k in zip(v, k3)])
        acc = max(acc, max((p + 2 * q + 2 * r + t) * ONE * six for p, q, r, t in zip(k1, k2, k3, k4)))
    import math
    return max(math.log2(big[0]) + 2 * F, math.log2(acc))
