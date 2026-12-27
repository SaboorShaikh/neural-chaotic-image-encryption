"""Integer LSTNet whose arithmetic is exact on any device.

Activations are integers in [-512, 512] (512 = 1.0) and weights are int8 (64 = 1.0).  A neuron
with at most 258 inputs therefore accumulates at most 258 * 127 * 512 < 2**24, and every partial
sum is an integer below 2**24.  Such integers are represented exactly by float32, so a float32
matrix product returns the exact integer result whatever the summation order, vector width, use
of fused multiply-add, number of threads or device.  Shifts become a multiplication by a power of
two followed by floor, which is exact as well.  The same source runs on NumPy and PyTorch.

Architecture (LSTNet of Lai et al., 2018): convolution over a window of 3 steps and 6 series,
GRU, optional skip-GRU (skip length 1), linear output and an autoregressive bypass.
"""
import hashlib
import io
import os
import numpy as np

MODELS = os.path.join(os.path.dirname(__file__), "models")
WSHIFT = 6                                       # weights are Q6
NAMES = ("conv.w", "conv.b", "out.w", "out.b", "ar.w")
GRU = ("xu", "xr", "xc", "hu", "hr", "hc", "bu", "br", "bc")


class Weights:
    """Integer parameters loaded from an .npz file."""

    def __init__(self, params, name="model"):
        self.p = {k: np.asarray(v) for k, v in params.items()}
        self.name = name
        self.filters = self.p["conv.w"].shape[1]
        self.hidden = self.p["g.hu"].shape[0]
        self.skip = "s.hu" in self.p

    @classmethod
    def load(cls, name):
        path = name if os.path.exists(name) else os.path.join(MODELS, name + ".npz")
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files}, os.path.splitext(os.path.basename(path))[0])

    @property
    def digest(self):
        """SHA-256 over all parameters in a fixed order; stored in every encrypted file."""
        h = hashlib.sha256()
        for k in sorted(self.p):
            a = self.p[k].astype("<i4")
            h.update(k.encode() + str(a.shape).encode() + a.tobytes())
        return h.digest()

    @property
    def count(self):
        return sum(v.size for v in self.p.values())

    def max_accumulator(self):
        """Largest absolute partial sum any neuron can reach (must stay below 2**24)."""
        worst = 0
        def bound(ws, b):
            return int((sum(np.abs(w.astype(np.int64)).sum(0) for w in ws) * 512 + np.abs(b.astype(np.int64))).max())
        p = self.p
        worst = max(worst, bound([p["conv.w"]], p["conv.b"]), bound([p["out.w"], p["ar.w"]], p["out.b"]))
        for c in ("g", "s") if self.skip else ("g",):
            for a in "urc":
                worst = max(worst, bound([p[f"{c}.x{a}"], p[f"{c}.h{a}"]], p[f"{c}.b{a}"]))
        return worst


class NumpyOps:
    """float32 by default; float64 and int64 give identical integers and are used in the tests."""

    def __init__(self, dtype=np.float32):
        self.dtype = np.dtype(dtype)
        self.isint = self.dtype.kind == "i"

    def array(self, a):
        return np.asarray(a, self.dtype)

    def zeros(self, shape):
        return np.zeros(shape, self.dtype)

    def cat(self, xs):
        return np.concatenate(xs, 1)

    def shr(self, a, n):
        return a >> n if self.isint else np.floor(a * self.dtype.type(2.0 ** -n))

    def clip(self, a, lo, hi):
        return np.clip(a, lo, hi)

    def numpy(self, a):
        return a.astype(np.int64)


class TorchOps:
    """CPU or GPU (CUDA, MPS) execution through PyTorch, float32."""

    def __init__(self, device="cpu", dtype=None):
        import torch
        # TF32 or other reduced-precision matrix products would break exactness
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        self.t, self.device, self.dtype = torch, device, dtype or torch.float32

    def array(self, a):
        return self.t.as_tensor(np.asarray(a, np.float32), dtype=self.dtype, device=self.device)

    def zeros(self, shape):
        return self.t.zeros(shape, dtype=self.dtype, device=self.device)

    def cat(self, xs):
        return self.t.cat(xs, 1)

    def shr(self, a, n):
        return self.t.floor(a * 2.0 ** -n)

    def clip(self, a, lo, hi):
        return self.t.clamp(a, lo, hi)

    def numpy(self, a):
        return a.cpu().numpy().astype(np.int64)


class IntLSTNet:
    """Streaming inference for many lanes at once: one call = one time step."""

    def __init__(self, weights, lanes, ops=None):
        self.w, self.o = weights, ops or NumpyOps()
        self.p = {k: self.o.array(v) for k, v in weights.p.items()}
        self.h = self.o.zeros((lanes, weights.hidden))
        self.s = self.o.zeros((lanes, weights.hidden))
        self.hist = self.o.zeros((lanes, 18))              # q(t), q(t-1), q(t-2)

    def _gru(self, c, x, h):
        p, o = self.p, self.o
        u = o.clip(o.shr(x @ p[c + ".xu"] + h @ p[c + ".hu"] + p[c + ".bu"], WSHIFT + 2) + 256, 0, 512)
        r = o.clip(o.shr(x @ p[c + ".xr"] + h @ p[c + ".hr"] + p[c + ".br"], WSHIFT + 2) + 256, 0, 512)
        k = o.clip(o.shr(x @ p[c + ".xc"] + o.shr(r * h + 256, 9) @ p[c + ".hc"] + p[c + ".bc"], WSHIFT), -511, 511)
        return h + o.shr(u * (k - h) + 256, 9)

    def step(self, q):
        """``q``: (6, lanes) integers.  Returns the (3, lanes) raw output accumulators."""
        p, o = self.p, self.o
        self.hist = o.cat([o.array(q.T), self.hist[:, :12]])
        x = o.clip(o.shr(self.hist @ p["conv.w"] + p["conv.b"], WSHIFT), 0, 511)
        self.h = self._gru("g", x, self.h)
        y = self.h @ p["out.w"][: self.w.hidden] + self.hist @ p["ar.w"] + p["out.b"]
        if self.w.skip:
            self.s = self._gru("s", x, self.s)
            y = y + self.s @ p["out.w"][self.w.hidden:]
        return o.numpy(y).T
