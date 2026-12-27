"""Binary expansions of pi, e, sqrt 2, sqrt 3 and the P-values of Appendix B of NIST SP 800-22 Rev. 1a."""
import os
import numpy as np

APPENDIX_B = {   # test: (pi, e, sqrt2, sqrt3) ; family members: Non-overlapping B=000000001 (index 0), RE x=+1 (index 4), REV x=-1 (index 8)
    "Frequency": (0.578211, 0.953749, 0.811881, 0.610051),
    "Block frequency": (0.380615, 0.211072, 0.833222, 0.473961),
    "Cumulative sums": ((0.628308, 0.663369), (0.669887, 0.724266), (0.879009, 0.957206), (0.917121, 0.689519)),
    "Runs": (0.419268, 0.561917, 0.313427, 0.261123),
    "Longest run of ones": (0.024390, 0.718945, 0.012117, 0.446726),
    "Binary matrix rank": (0.083553, 0.306156, 0.823810, 0.314498),
    "Spectral (DFT)": (0.010186, 0.847187, 0.581909, 0.776046),
    "Non-overlapping template": (0.165757, 0.078790, 0.569461, 0.532235),
    "Overlapping template": (0.296897, 0.110434, 0.791982, 0.082716),
    "Universal": (0.669012, 0.282568, 0.130805, 0.165981),
    "Approximate entropy": (0.361595, 0.700073, 0.884740, 0.180481),
    "Random excursions": (0.844143, 0.786868, 0.216235, 0.783283),
    "Random excursions variant": (0.760966, 0.826009, 0.566118, 0.155066),
    "Linear complexity": (0.255475, 0.826335, 0.317127, 0.346469),
    "Serial": (0.143005, 0.766182, 0.861925, 0.157500),
}
MEMBER = {"Non-overlapping template": 0, "Random excursions": 4, "Random excursions variant": 8}
CACHE = os.path.join(os.path.dirname(__file__), ".constants.npz")


def constants(n=1_000_000):
    """First n bits of the binary expansion (integer part included), as used by NIST."""
    if os.path.exists(CACHE):
        with np.load(CACHE) as f:
            return [f[k] for k in ("pi", "e", "sqrt2", "sqrt3")]
    import mpmath
    mpmath.mp.prec = n + 64
    out = []
    for x in (mpmath.pi, mpmath.e, mpmath.sqrt(2), mpmath.sqrt(3)):
        s = bin(int(mpmath.floor(x * mpmath.mpf(2) ** (n + 16))))[2:2 + n]
        out.append(np.frombuffer(s.encode(), np.uint8) - 48)
    np.savez_compressed(CACHE, pi=out[0], e=out[1], sqrt2=out[2], sqrt3=out[3])
    return out
