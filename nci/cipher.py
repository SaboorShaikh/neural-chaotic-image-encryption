"""TSSDD-AE: two-stage scrambling and dynamic diffusion with authentication.

Keys (synthetic-IV construction, so the keystream depends on the image):

    Kmac, Kenc = HMAC-SHA256(master, "NCI1-mac"), HMAC-SHA256(master, "NCI1-enc")
    tag        = HMAC-SHA256(Kmac, nonce || len(header) || header || image)
    session    = HMAC-SHA256(Kenc, nonce || tag)

Encryption of the byte string P (padded to a multiple of 8) under the session keystream:

    stage 1   pixel scrambling over all channels, then bit scrambling
              (rotation, 8x8 bit transposition, rotation)
    stage 2   forward / backward / forward / backward chaining on 32-bit words, with a
              position-dependent choice among four keyed S-boxes and a bit transposition
              between passes; the last pass adds fresh keystream to every word

Everything is integer arithmetic on explicit little-endian types and every step is a bijection.
"""
import hashlib
import hmac
import numpy as np
from .keystream import keystream, keystreams, LANES

M64 = [(np.uint64(7), np.uint64(0x00AA00AA00AA00AA)),
       (np.uint64(14), np.uint64(0x0000CCCC0000CCCC)),
       (np.uint64(28), np.uint64(0x00000000F0F0F0F0))]


def _hmac(key, *parts):
    h = hmac.new(key, digestmod=hashlib.sha256)
    for p in parts:
        h.update(p)
    return h.digest()


def derive(master, nonce, header, image_bytes=None, tag=None):
    """Return (tag, session key).  Encryption passes the image, decryption the received tag."""
    if tag is None:
        tag = _hmac(_hmac(master, b"NCI1-mac"), nonce, len(header).to_bytes(8, "little"), header, image_bytes)
    return tag, _hmac(_hmac(master, b"NCI1-enc"), nonce, tag)


def bit_transpose(a):
    """Transpose every group of 8 bytes as an 8x8 bit matrix (self-inverse)."""
    x = a.view("<u8").copy()
    for s, m in M64:
        t = (x ^ (x >> s)) & m
        x ^= t ^ (t << s)
    return x.view(np.uint8)


def _rotl(a, r):
    return (a << r) | (a >> ((8 - r) & 7))


def _rotr(a, r):
    return (a >> r) | (a << ((8 - r) & 7))


class Schedule:
    """Slices the keystream of an n-byte image into disjoint parts: permutation keys (4n bytes),
    three masks (3n), control bytes (n), final mask (n) and four S-boxes (4096)."""

    def __init__(self, ks, n):
        self.n = n
        self.perm = np.argsort(ks[:4 * n].view("<u4"), kind="stable")
        self.masks = [ks[(4 + i) * n:(5 + i) * n].view("<u4") for i in range(3)]
        ctl = ks[7 * n:8 * n]
        self.r1, self.r2 = ctl & 7, (ctl >> 3) & 7
        self.sel = (ctl >> 6).astype(np.uint16) << 8
        self.final = ks[8 * n:9 * n].view("<u4")
        box = ks[9 * n:9 * n + 4096].view("<u4").reshape(4, 256)
        sb = np.argsort(box, axis=1, kind="stable").astype(np.uint8)
        self.sbox = sb.ravel()
        inv = np.empty_like(sb)
        np.put_along_axis(inv, sb.astype(np.int64), np.arange(256, dtype=np.uint8)[None], 1)
        self.inv = inv.ravel()

    @staticmethod
    def size(n):
        return 9 * n + 4096


def _padded(n):
    return n + (-n) % 8


def encrypt_bytes(data, ks):
    n = _padded(len(data))
    k = Schedule(ks, n)
    a = np.zeros(n, np.uint8)
    a[:len(data)] = data
    a = _rotl(bit_transpose(_rotl(a[k.perm], k.r1)), k.r2)                    # stage 1
    for i in range(4):                                                        # stage 2
        w = a.view("<u4") + (k.masks[i] if i < 3 else k.final)
        w = np.cumsum(w, dtype="<u4") if i % 2 == 0 else np.cumsum(w[::-1], dtype="<u4")[::-1]
        a = np.ascontiguousarray(w).view(np.uint8)
        if i < 3:
            a = bit_transpose(k.sbox[k.sel | a])
    return a


def decrypt_bytes(cipher, ks, length):
    n = len(cipher)
    k = Schedule(ks, n)
    a = np.array(cipher, np.uint8)
    for i in (3, 2, 1, 0):
        if i < 3:
            a = k.inv[k.sel | bit_transpose(a)]
        w = a.view("<u4")
        d = w.copy()
        if i % 2 == 0:
            d[1:] -= w[:-1]
        else:
            d[:-1] -= w[1:]
        a = (d - (k.masks[i] if i < 3 else k.final)).view(np.uint8)
    a = _rotr(bit_transpose(_rotr(a, k.r2)), k.r1)
    out = np.empty(n, np.uint8)
    out[k.perm] = a
    return out[:length]


def session_keystream(session, n, model="full", lanes=LANES, hybrid=True, ops=None):
    return keystream(session, Schedule.size(_padded(n)), model, lanes, ops, hybrid)


def session_keystreams(sessions, n, model="full", lanes=LANES, hybrid=True, ops=None):
    return keystreams(sessions, Schedule.size(_padded(n)), model, lanes, ops, hybrid)
