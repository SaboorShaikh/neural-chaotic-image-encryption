"""Chosen-plaintext attack on TSSDD when a keystream is used for more than one image.

TSSDD is affine over GF(2).  Writing W for a cipher channel, the two XOR chains give

    W(i) ^ W(i+1) = N(i) ^ Zb(i),     N(i) ^ N(i-1) = K(i) ^ Zf(i),     K(i) = P(idx(i)) ^ F(i)

so for two images encrypted under the same keystream every key term cancels in the XOR of the two
ciphertexts and D(i) = dW(i-1) ^ dW(i+1) = dP(idx(i)).  With the all-zero image as reference the
permutation is read off byte by byte: ceil(log256(MN)) further images whose pixels spell their own
position are enough.  No equation has to be solved and the key is never needed.
"""
import math
import numpy as np


def _undo(d):
    """Difference of two cipher channels -> permuted plaintext difference."""
    n = d ^ np.append(d[1:], np.uint8(0))
    return n ^ np.insert(n[:-1], 0, np.uint8(0))


def recover(oracle, h, w):
    """Return an equivalent key (reference ciphertext, permutations) using 1 + ceil(log256 MN) queries."""
    mn = h * w
    ref = oracle(np.zeros((h, w, 3), np.uint8))
    digits = max(1, math.ceil(math.log(mn, 256)))
    pos = np.arange(mn)
    idx = np.zeros((3, mn), np.int64)
    for d in range(digits):
        chosen = ((pos >> (8 * d)) & 255).astype(np.uint8).reshape(h, w)
        c = oracle(np.repeat(chosen[..., None], 3, -1))
        for ch in range(3):
            idx[ch] |= _undo((c ^ ref)[..., ch].ravel()).astype(np.int64) << (8 * d)
    return ref, idx, 1 + digits


def decrypt(cip, ref, idx):
    h, w, _ = cip.shape
    out = np.empty_like(cip)
    for ch in range(3):
        p = np.empty(h * w, np.uint8)
        p[idx[ch]] = _undo((cip ^ ref)[..., ch].ravel())
        out[..., ch] = p.reshape(h, w)
    return out
