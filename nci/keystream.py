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


class TorchGenerator:
    """The same generator with every step on a PyTorch device (a CUDA GPU, or the CPU).

    Chaos runs in int64 and the network in float32 on the device, so no data crosses to the host
    until the end. Integer arithmetic is exact everywhere, and the network is exact in float32 by
    the 2**24 bound (lstnet.Weights.max_accumulator), so the output equals Generator's bit for bit.
    """

    def __init__(self, session, weights="full", lanes=LANES, ops=None, warmup=WARMUP):
        from .lstnet import TorchOps
        self.o = ops if ops is not None else TorchOps("cpu")
        t, dev = self.o.t, self.o.device
        self.t = t
        w = weights if isinstance(weights, Weights) else Weights.load(weights)
        sessions = [session] if isinstance(session, (bytes, bytearray)) else list(session)
        raw = np.concatenate([_seed(x, lanes) for x in sessions], 1)
        self.lanes, self.count, self.w = lanes, len(sessions), w
        self.s = t.as_tensor(chaos.seed_states(raw), dtype=t.int64, device=dev)
        self.lim = t.as_tensor(chaos.LIM, dtype=t.int64, device=dev)
        self.off = t.as_tensor(chaos.OFFSET, dtype=t.int64, device=dev)
        self.idx = t.as_tensor(chaos.INPUTS, dtype=t.long, device=dev)
        self.p = {k: self.o.array(v) for k, v in w.p.items()}
        n = lanes * self.count
        self.h, self.sk = self.o.zeros((n, w.hidden)), self.o.zeros((n, w.hidden))
        self.hist = self.o.zeros((n, 18))
        for _ in range(warmup):
            self.advance()

    def _step_chaos(self):
        s = list(self.s)
        new = self.t.stack(chaos._rk4(chaos._lorenz, s[:4], 7, chaos.SIXTH_LOR)
                           + chaos._rk4(chaos._chen, s[4:], 8, chaos.SIXTH_CHE))
        return self.t.maximum(self.t.minimum(new, self.lim), -self.lim)

    def _net(self, q):
        from .lstnet import WSHIFT
        o, p, w = self.o, self.p, self.w
        self.hist = o.cat([q.T.to(o.dtype), self.hist[:, :12]])
        x = o.clip(o.shr(self.hist @ p["conv.w"] + p["conv.b"], WSHIFT), 0, 511)

        def gru(c, x, h):
            u = o.clip(o.shr(x @ p[c + ".xu"] + h @ p[c + ".hu"] + p[c + ".bu"], WSHIFT + 2) + 256, 0, 512)
            r = o.clip(o.shr(x @ p[c + ".xr"] + h @ p[c + ".hr"] + p[c + ".br"], WSHIFT + 2) + 256, 0, 512)
            k = o.clip(o.shr(x @ p[c + ".xc"] + o.shr(r * h + 256, 9) @ p[c + ".hc"] + p[c + ".bc"], WSHIFT), -511, 511)
            return h + o.shr(u * (k - h) + 256, 9)

        self.h = gru("g", x, self.h)
        y = self.h @ p["out.w"][: w.hidden] + self.hist @ p["ar.w"] + p["out.b"]
        if w.skip:
            self.sk = gru("s", x, self.sk)
            y = y + self.sk @ p["out.w"][w.hidden:]
        return y.to(self.t.int64).T

    def advance(self):
        s = self._step_chaos()
        q = self.t.clamp((s[self.idx] - self.off) >> 20, -511, 511)
        y = self._net(q)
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
        steps = -(-n // (6 * self.lanes))
        out = self.t.empty((steps, 3, self.count * self.lanes), dtype=self.t.int32, device=self.o.device)
        for i in range(steps):
            out[i] = self.words()
        out = out.cpu().numpy().astype("<u2").reshape(steps, 3, self.count, self.lanes)
        out = np.ascontiguousarray(out.transpose(2, 0, 1, 3)).reshape(self.count, -1).view(np.uint8)[:, :n]
        return out[0] if self.count == 1 else out


def _generator(session, weights, lanes, ops):
    return (TorchGenerator if getattr(ops, "t", None) is not None else Generator)(session, weights, lanes, ops)


def _xof(session, n):
    return np.frombuffer(hashlib.shake_256(b"NCI1-xof" + session).digest(n), np.uint8)


def keystream(session, n, weights="full", lanes=LANES, ops=None, hybrid=False):
    """``n`` keystream bytes as a uint8 array."""
    k = _generator(session, weights, lanes, ops).bytes(n)
    return k ^ _xof(session, n) if hybrid else k


def keystreams(sessions, n, weights="full", lanes=LANES, ops=None, hybrid=False):
    """Keystreams of several sessions computed together; row i equals keystream(sessions[i], n)."""
    k = _generator(list(sessions), weights, lanes, ops).bytes(n).reshape(len(sessions), n)
    return np.stack([r ^ _xof(s, n) for r, s in zip(k, sessions)]) if hybrid else k
