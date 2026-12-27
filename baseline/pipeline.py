"""Key -> chaotic systems -> LSTNet -> Eq. (3) -> TSSDD, as in Figs. 5 and 6 of Zhou et al."""
import os
import numpy as np
import torch
from .chaos import trajectories
from .lstnet import LSTNet
from . import tssdd

COLS = [0, 1, 2, 4, 5, 6]                                     # x, y, z of Lorenz + x', y', z' of Chen
LO = np.array([-25, -30, 0, -26, -30, 0], np.float32)
HI = np.array([25, 30, 50, 26, 30, 50], np.float32)
MODEL = os.path.join(os.path.dirname(__file__), "lstnet_float.pt")


def random_key(rng):
    """Seven initial values with 14 decimals (the paper's key; r is fixed)."""
    return np.round(rng.uniform(-10, 10, 7) + np.array([0, 0, 20, 0, 0, 0, 20]), 14)


def windows(states):
    """(n, 7) states -> normalised inputs (n - 3, 3, 6) and next-step targets (n - 3, 3)."""
    s = ((states[:, COLS].astype(np.float32) - LO) / (HI - LO))
    x = np.stack([s[:-3], s[1:-2], s[2:-1]], 1)
    return x, s[3:, :3]


def load_model(path=MODEL):
    net = LSTNet()
    net.load_state_dict(torch.load(path, weights_only=True))
    return net.eval()


@torch.no_grad()
def signals(net, key7, n, batch=65536, dtype=torch.float32):
    """The three "new chaotic signals" a^R, a^G, a^B and the driving Lorenz states."""
    st = trajectories(key7, n + 3)
    x, _ = windows(st)
    net = net.to(dtype)
    out = [net(torch.from_numpy(x[i:i + batch]).to(dtype)) for i in range(0, n, batch)]
    return torch.cat(out).double().numpy(), st[3:n + 3, :3]


def keystreams(net, key7, h, w, **kw):
    a, x = signals(net, key7, 8 * h * w, **kw)
    return tssdd.standardise(a, x, h * w)
