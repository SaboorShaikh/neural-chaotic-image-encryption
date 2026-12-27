"""Documents two properties of the original scheme (baseline/) that motivated this work."""
import numpy as np
import pytest
from baseline import tssdd, attack_cpa


def random_keystreams(h, w, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.05, 0.95, (8 * h * w, 3))
    x = rng.uniform(-20, 20, (8 * h * w, 3))
    return tssdd.standardise(a, x, h * w)


def test_chosen_plaintext_attack():
    h, w = 64, 64
    z = random_keystreams(h, w)
    secret = np.random.default_rng(1).integers(0, 256, (h, w, 3), dtype=np.uint8)
    oracle = lambda p: tssdd.encrypt(p, *z)
    ref, idx, queries = attack_cpa.recover(oracle, h, w)
    assert queries == 3
    assert (attack_cpa.decrypt(oracle(secret), ref, idx) == secret).mean() > 0.999


def test_decryption_is_not_always_exact():
    """Rule "Otherwise L(i) = 1" (Q(i) = 4MN) is not invertible: some keys lose bits."""
    img = np.random.default_rng(2).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    lost = 0
    for s in range(40):
        z = random_keystreams(32, 32, s)
        lost += int(np.unpackbits(tssdd.decrypt(tssdd.encrypt(img, *z), *z) ^ img).sum())
    assert lost > 0
