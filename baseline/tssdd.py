"""Section 3 of Zhou et al.: the TSSDD colour image cipher, implemented as printed.

Every array is indexed exactly as in the paper; the only change is that the loops over i are
written with NumPy.  Where the printed rule is ambiguous the choice is stated in a comment.
"""
import numpy as np


def standardise(a, x, mn):
    """Eq. (3): signals a (8MN, 3) and Lorenz states x (8MN, 3) -> integer sequences Z, Q, M."""
    aa = np.abs(a.astype(np.float64))
    z = np.mod(np.floor(aa * 1e16), 256).astype(np.uint8)
    q = (np.mod(np.floor(np.mod(aa, 1.0) * 1e16), 8 * mn) + 1).astype(np.int64)
    m = (np.mod(np.floor(aa - np.abs(x) * 1e16), 3)).astype(np.int64)      # 0,1,2 = "1,2,3"
    return z, q, m


def _bitmask(q, mn):
    """Step 2 rule: a bit is flipped iff Q < 4MN.  Returns the flips packed per pixel, and the
    positions where Q == 4MN, for which the paper prints "Otherwise, L = 1"."""
    flips = np.packbits((q < 4 * mn).reshape(mn, 8), axis=1).ravel()
    stuck = np.packbits((q == 4 * mn).reshape(mn, 8), axis=1).ravel()
    return flips, stuck


def encrypt(img, z, q, m, r0=0x5A, r1=0xA5):
    h, w, _ = img.shape
    mn = h * w
    out = np.empty_like(img)
    pos = np.arange(mn)
    for ch in range(3):
        idx = np.argsort(q[:mn, ch], kind="stable")            # Eq. (5)
        p = img[..., ch].ravel()[idx]
        flips, stuck = _bitmask(q[:, ch], mn)                  # Step 2
        k = (p ^ flips) | stuck
        sel = m[:mn, ch]
        zf = z[pos, sel].copy()                                # forward keystream, dynamic choice
        zb = z[mn + pos, sel].copy()                           # backward keystream (second MN terms)
        zf[0] = z[0, ch] ^ r0
        zb[-1] = z[2 * mn - 1, ch] ^ r1
        n = np.bitwise_xor.accumulate(k ^ zf)                  # forward diffusion
        wv = np.bitwise_xor.accumulate((n ^ zb)[::-1])[::-1]   # backward diffusion
        out[..., ch] = wv.reshape(h, w)
    return out


def decrypt(cip, z, q, m, r0=0x5A, r1=0xA5):
    h, w, _ = cip.shape
    mn = h * w
    out = np.empty_like(cip)
    pos = np.arange(mn)
    for ch in range(3):
        idx = np.argsort(q[:mn, ch], kind="stable")
        flips, _ = _bitmask(q[:, ch], mn)
        sel = m[:mn, ch]
        zf = z[pos, sel].copy()
        zb = z[mn + pos, sel].copy()
        zf[0] = z[0, ch] ^ r0
        zb[-1] = z[2 * mn - 1, ch] ^ r1
        wv = cip[..., ch].ravel()
        n = wv ^ np.append(wv[1:], np.uint8(0)) ^ zb
        k = n ^ np.insert(n[:-1], 0, np.uint8(0)) ^ zf
        p = k ^ flips
        inv = np.empty(mn, np.uint8)
        inv[idx] = p
        out[..., ch] = inv.reshape(h, w)
    return out
