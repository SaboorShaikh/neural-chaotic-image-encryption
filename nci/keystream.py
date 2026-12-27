"""Keystream generator: integer chaos -> integer LSTNet -> feedback -> 16-bit words.

    seed        = SHAKE-256("NCI1-lanes" || session key)
    every step  : s <- RK4(s);  y <- LSTNet(s);  s(x, y, x') <- s + (y >> 8);
                  word_j = ((s_j mod 2**24 | 1) * (s'_j mod 2**24 | 1) >> 16) + 40503 * y_j  (mod 2**16)

j = 0, 1, 2 are the three "new chaotic signals".  The first WARMUP steps are discarded.
``hybrid=True`` additionally XORs the SHAKE-256 stream of the same session key, so the result is
at least as hard to distinguish from random as the stronger of the two generators.
"""
import hashlib
import numpy as np
from . import chaos
from .lstnet import IntLSTNet, NumpyOps, Weights

LANES = 1024
WARMUP = 64
MASK = (1 << chaos.F) - 1


def _seed(session, lanes):
    return np.frombuffer(hashlib.shake_256(b"NCI1-lanes" + session).digest(28 * lanes), "<u4").reshape(7, lanes)


class Generator:
    """``session`` is a bytes key, or a list of keys that are processed side by side."""

    def __init__(self, session, weights="full", lanes=LANES, ops=None, warmup=WARMUP):
        w = weights if isinstance(weights, Weights) else Weights.load(weights)
        sessions = [session] if isinstance(session, (bytes, bytearray)) else list(session)
        raw = np.concatenate([_seed(x, lanes) for x in sessions], 1)
        self.lanes, self.count = lanes, len(sessions)
        self.s = chaos.seed_states(raw)
        self.net = IntLSTNet(w, lanes * self.count, ops)
        self.y = None
        for _ in range(warmup):
            self.advance()

    def advance(self):
        """One time step.  Returns the raw network outputs, shape (3, lanes)."""
        s = chaos.step(self.s)
        y = self.net.step(chaos.network_inputs(s))
        s[0] += y[0] >> 8
        s[1] += y[1] >> 8
        s[4] += y[2] >> 8
        self.s, self.y = s, y
        return y

    def words(self):
        y = self.advance()
        a = (self.s[0:3] & MASK) | 1
        b = (self.s[4:7] & MASK) | 1
        return (((a * b) >> 16) + 40503 * y) & 0xFFFF

    def bytes(self, n):
        """n bytes per session: shape (n,) for one session, (sessions, n) for several."""
        steps = -(-n // (6 * self.lanes))
        out = np.empty((steps, 3, self.count, self.lanes), "<u2")
        for i in range(steps):
            out[i] = self.words().reshape(3, self.count, self.lanes)
        out = np.ascontiguousarray(out.transpose(2, 0, 1, 3)).reshape(self.count, -1).view(np.uint8)[:, :n]
        return out[0] if self.count == 1 else out


def _xof(session, n):
    return np.frombuffer(hashlib.shake_256(b"NCI1-xof" + session).digest(n), np.uint8)


def keystream(session, n, weights="full", lanes=LANES, ops=None, hybrid=False):
    """``n`` keystream bytes as a uint8 array."""
    k = Generator(session, weights, lanes, ops).bytes(n)
    return k ^ _xof(session, n) if hybrid else k


def keystreams(sessions, n, weights="full", lanes=LANES, ops=None, hybrid=False):
    """Keystreams of several sessions computed together; row i equals keystream(sessions[i], n)."""
    k = Generator(list(sessions), weights, lanes, ops).bytes(n).reshape(len(sessions), n)
    return np.stack([r ^ _xof(s, n) for r, s in zip(k, sessions)]) if hybrid else k
