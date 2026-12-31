import hashlib
import os
import shutil
import subprocess
import sys
import numpy as np
import pytest
from nci import chaos, cipher, container
from nci.keystream import keystream, keystreams
from nci.lstnet import NumpyOps, Weights

KEY = bytes(range(32))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Known-answer values: any change to the format or the arithmetic changes them.
KAT_KEYSTREAM = {"light": "53e4b35690922d56a21c72157de35361012b47d86a69fb30aa35ff465286523f", "full": "3720c32f85140c0164211ebc9fe7c8981c5462771b5965c031423c5ca80217a1"}
KAT_BLOB = "81b50b966b12d554e03e76e73aa8420dbf2c7054325a6d895587752636a51f4b"


def sha(b):
    return hashlib.sha256(np.ascontiguousarray(b).tobytes() if isinstance(b, np.ndarray) else b).hexdigest()


@pytest.mark.parametrize("model", ["light", "full"])
def test_known_answer_keystream(model):
    assert sha(keystream(KEY, 6 * 256 * 8, model, lanes=256)) == KAT_KEYSTREAM[model]


def test_known_answer_blob():
    img = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    assert sha(container.encrypt(img, KEY, "light", nonce=bytes(16))) == KAT_BLOB


@pytest.mark.parametrize("model", ["light", "full"])
def test_backends_identical(model):
    ref = keystream(KEY, 6 * 64 * 20, model, lanes=64)
    for dt in (np.float64, np.int64):
        assert (keystream(KEY, 6 * 64 * 20, model, lanes=64, ops=NumpyOps(dt)) == ref).all()
    torch = pytest.importorskip("torch")
    from nci.lstnet import TorchOps
    assert (keystream(KEY, 6 * 64 * 20, model, lanes=64, ops=TorchOps()) == ref).all()


@pytest.mark.parametrize("model", ["light", "full"])
def test_integer_bounds(model):
    assert Weights.load(model).max_accumulator() < 2 ** 24      # float32 products stay exact
    assert chaos.worst_case_bits() < 63                          # int64 never overflows


def test_batched_keystreams():
    ss = [os.urandom(32) for _ in range(3)]
    k = keystreams(ss, 999, "light", lanes=8, hybrid=True)
    for s, row in zip(ss, k):
        assert (row == keystream(s, 999, "light", lanes=8, hybrid=True)).all()


@pytest.mark.parametrize("shape,dtype", [((64, 48, 3), np.uint8), ((37, 51), np.uint8), ((1, 1), np.uint8),
                                         ((5, 32, 32), np.uint8), ((40, 40), np.uint16), ((33, 17), np.int16)])
def test_roundtrip(shape, dtype):
    rng = np.random.default_rng(0)
    info = np.iinfo(dtype)
    img = rng.integers(info.min, info.max, shape, endpoint=True).astype(dtype)
    for hybrid in (False, True):
        out = container.decrypt(container.encrypt(img, KEY, "light", hybrid), KEY)
        assert out.dtype == img.dtype and out.shape == img.shape and (out == img).all()


def test_cipher_inverse_and_avalanche():
    rng = np.random.default_rng(1)
    p = rng.integers(0, 256, 3000, dtype=np.uint8)
    ks = cipher.session_keystream(bytes(32), len(p), "light", hybrid=False)
    c = cipher.encrypt_bytes(p, ks)
    assert (cipher.decrypt_bytes(c, ks, len(p)) == p).all()
    q = p.copy(); q[1234] ^= 1
    assert (cipher.encrypt_bytes(q, ks) != c).mean() > 0.99


def test_nonce_and_siv():
    img = np.zeros((32, 32, 3), np.uint8)
    a, b = container.encrypt(img, KEY, "light"), container.encrypt(img, KEY, "light")
    assert a != b                                                # fresh nonce
    n = os.urandom(16)
    assert container.encrypt(img, KEY, "light", nonce=n) == container.encrypt(img, KEY, "light", nonce=n)


def test_tamper_and_wrong_key():
    img = np.random.default_rng(2).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    blob = container.encrypt(img, KEY, "light")
    hl = len(container.parse(blob)[1])
    for pos in (len(blob) - 1, 8 + hl + 3, 8 + hl + 20, 8 + hl + 60):    # body, nonce, tag, body
        bad = bytearray(blob); bad[pos] ^= 0x10
        with pytest.raises(container.AuthenticationError):
            container.decrypt(bytes(bad), KEY)
    with pytest.raises(container.AuthenticationError):
        container.decrypt(blob, bytes(31) + b"\x01")
    with pytest.raises(container.AuthenticationError):
        container.decrypt(blob[:-8], KEY)
    head = container.parse(blob)[1]
    new = head.replace(b'"hybrid": true', b'"hybrid": false')
    forged = blob[:4] + len(new).to_bytes(4, "little") + new + blob[8 + len(head):]
    with pytest.raises(container.AuthenticationError):
        container.decrypt(forged, KEY)


def test_tiles_confine_damage():
    img = np.random.default_rng(3).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    blob = container.encrypt_tiles(img, KEY, 64)
    out, ok = container.decrypt_tiles(blob, KEY)
    assert ok.all() and (out == img).all()
    bad = bytearray(blob); bad[-100] ^= 1
    out, ok = container.decrypt_tiles(bytes(bad), KEY)
    assert ok.mean() == 0.75 and (out[ok] == img[ok]).all()


@pytest.mark.skipif(not shutil.which("gcc"), reason="needs gcc")
@pytest.mark.parametrize("model", ["light", "full"])
def test_c_reference(model, tmp_path):
    for f in ("main.c", "nci_ref.c"):
        shutil.copy(os.path.join(ROOT, "c", f), tmp_path)
    subprocess.run([sys.executable, "-m", "c.export", model, str(tmp_path / "nci_weights.h")], check=True, cwd=ROOT)
    exe = tmp_path / "nci"
    subprocess.run(["gcc", "-O2", "-o", str(exe), str(tmp_path / "main.c")], check=True)
    out = subprocess.run([str(exe), KEY.hex(), "8", "256"], capture_output=True, check=True).stdout
    assert out == keystream(KEY, 6 * 8 * 256, model, lanes=256).tobytes()


def test_torch_generator_matches_numpy():
    """The device-side generator (used for the GPU) gives the same bytes as the NumPy one."""
    torch = pytest.importorskip("torch")
    from nci.lstnet import TorchOps
    ops = TorchOps("cuda" if torch.cuda.is_available() else "cpu")
    s = bytes(range(32))
    for model, lanes in (("light", 1024), ("full", 256)):
        assert np.array_equal(keystream(s, 30000, model, lanes=lanes),
                              keystream(s, 30000, model, lanes=lanes, ops=ops))
