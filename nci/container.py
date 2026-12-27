"""Encrypted file format and the high-level ``encrypt`` / ``decrypt`` functions.

    "NCI1" | uint32 header length | header (JSON) | nonce (16) | tag (32) | ciphertext

The header is authenticated.  It records shape, dtype, model name and the SHA-256 of the model
parameters, so a receiver with a different model is told so instead of getting noise.
"""
import hmac
import json
import os
import struct
import numpy as np
from . import cipher
from .keystream import LANES
from .lstnet import Weights

MAGIC = b"NCI1"
_cache = {}


class AuthenticationError(ValueError):
    """The file was modified, truncated, or the key is wrong."""


def _model(name):
    if name not in _cache:
        _cache[name] = Weights.load(name)
    return _cache[name]


def new_key():
    return os.urandom(32)


def _check(key):
    if len(key) != 32:
        raise ValueError("the master key must be 32 bytes")


def _header(image, model, w, hybrid, extra, lanes):
    le = np.ascontiguousarray(image, image.dtype.newbyteorder("<"))
    head = json.dumps(dict(shape=list(image.shape), dtype=le.dtype.str, model=model, weights=w.digest.hex(),
                           lanes=lanes, hybrid=bool(hybrid), extra=extra or {}), sort_keys=True).encode()
    return le.tobytes(), head


def _validate(image):
    image = np.asarray(image)
    if image.dtype.kind not in "ui" or image.dtype.itemsize > 2 or image.size == 0:
        raise ValueError("expected a non-empty 8- or 16-bit integer array")
    return image


def encrypt(image, key, model="full", hybrid=True, nonce=None, extra=None, ops=None, lanes=LANES):
    """Encrypt a uint8/uint16 array of any shape.  Returns bytes."""
    return encrypt_many([image], key, model, hybrid, [nonce], [extra], ops, lanes)[0]


def encrypt_many(imgs, key, model="full", hybrid=True, nonces=None, extras=None, ops=None, lanes=LANES):
    """Encrypt several arrays of the same size at once (e.g. video frames).  Each result is
    identical to a separate call of ``encrypt`` with the same nonce."""
    _check(key)
    imgs = [_validate(i) for i in imgs]
    if len({i.nbytes for i in imgs}) != 1:
        raise ValueError("encrypt_many needs arrays of equal size")
    w = _model(model)
    nonces = nonces or [None] * len(imgs)
    extras = extras or [None] * len(imgs)
    parts = []
    for img, nonce, extra in zip(imgs, nonces, extras):
        raw, head = _header(img, model, w, hybrid, extra, lanes)
        nonce = os.urandom(16) if nonce is None else nonce
        tag, session = cipher.derive(key, nonce, head, raw)
        parts.append((raw, head, nonce, tag, session))
    ks = cipher.session_keystreams([p[4] for p in parts], len(parts[0][0]), w, lanes, hybrid, ops)
    out = []
    for (raw, head, nonce, tag, _), k in zip(parts, ks):
        body = cipher.encrypt_bytes(np.frombuffer(raw, np.uint8), k)
        out.append(MAGIC + struct.pack("<I", len(head)) + head + nonce + tag + body.tobytes())
    return out


def parse(blob):
    if blob[:4] != MAGIC:
        raise ValueError("not an NCI1 file")
    n, = struct.unpack("<I", blob[4:8])
    head = blob[8:8 + n]
    meta = json.loads(head)
    p = 8 + n
    return meta, head, blob[p:p + 16], blob[p + 16:p + 48], np.frombuffer(blob, np.uint8, offset=p + 48)


def cipher_view(blob):
    """The ciphertext as an array shaped like the image (for display and statistics)."""
    meta, _, _, _, body = parse(blob)
    size = int(np.prod(meta["shape"])) * np.dtype(meta["dtype"]).itemsize
    return body[:size].view(meta["dtype"]).reshape(meta["shape"])


def decrypt(blob, key, allow_damaged=False, ops=None):
    """Decrypt and verify.  With ``allow_damaged`` returns (image, is_authentic) and never raises
    on a failed tag; use it only to inspect a damaged file."""
    _check(key)
    meta, head, nonce, tag, body = parse(blob)
    w = _model(meta["model"])
    if w.digest.hex() != meta["weights"]:
        raise ValueError("the file was made with different model weights")
    dt = np.dtype(meta["dtype"])
    size = int(np.prod(meta["shape"])) * dt.itemsize
    if not 1 <= meta["lanes"] <= 65536:
        raise ValueError("invalid number of lanes")
    if len(body) != cipher._padded(size):
        raise AuthenticationError("ciphertext length does not match the header")
    _, session = cipher.derive(key, nonce, head, tag=tag)
    ks = cipher.session_keystream(session, size, w, meta["lanes"], meta["hybrid"], ops)
    raw = cipher.decrypt_bytes(body, ks, size).tobytes()
    good = hmac.compare_digest(cipher.derive(key, nonce, head, raw)[0], tag)
    if not good and not allow_damaged:
        raise AuthenticationError("authentication failed: wrong key or modified file")
    img = np.frombuffer(raw, dt).reshape(meta["shape"]).copy()
    return (img, good) if allow_damaged else img


# ---------------------------------------------------------------------------------------------
# Tiled mode: every tile is an independent, separately authenticated NCI1 message, so damage to
# part of a file (cropping, burst errors) is confined to the affected tiles and is detected.

TMAGIC = b"NCIT"


def encrypt_tiles(image, key, tile=64, model="light", hybrid=True, lanes=128):
    image = np.asarray(image)
    h, w = image.shape[:2]
    blobs = []
    for r in range(0, h, tile):
        for c in range(0, w, tile):
            blobs.append(encrypt(image[r:r + tile, c:c + tile], key, model, hybrid,
                                 extra={"tile": [r, c], "image": [h, w]}, lanes=lanes))
    head = json.dumps(dict(shape=list(image.shape), dtype=image.dtype.str, tile=tile,
                           sizes=[len(b) for b in blobs])).encode()
    return TMAGIC + struct.pack("<I", len(head)) + head + b"".join(blobs)


def decrypt_tiles(blob, key):
    """Returns (image, mask of authentic pixels).  Damaged or missing tiles are zero."""
    if blob[:4] != TMAGIC:
        raise ValueError("not an NCIT file")
    n, = struct.unpack("<I", blob[4:8])
    meta = json.loads(blob[8:8 + n])
    img = np.zeros(meta["shape"], meta["dtype"])
    ok = np.zeros(meta["shape"][:2], bool)
    p = 8 + n
    for size in meta["sizes"]:
        part = blob[p:p + size]
        p += size
        try:
            tm = parse(part)[0]
            r, c = tm["extra"]["tile"]
            t, good = decrypt(part, key, allow_damaged=True)
        except (ValueError, KeyError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if good and list(tm["extra"]["image"]) == meta["shape"][:2]:
            img[r:r + t.shape[0], c:c + t.shape[1]] = t
            ok[r:r + t.shape[0], c:c + t.shape[1]] = True
    return img, ok
