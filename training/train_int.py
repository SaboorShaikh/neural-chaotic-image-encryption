"""Quantisation-aware training of the integer LSTNet (full and light variants).

    python -m training.train_int full
    python -m training.train_int light

The training data are trajectories of the integer chaotic systems, so no dataset is needed.
The network predicts the Lorenz state HORIZON steps ahead from the six quantised series.
"""
import json, os, sys, time
import numpy as np
import torch
from torch import nn
from nci import chaos
from nci.lstnet import Weights, MODELS

HORIZON = 16
SIZES = {"full": dict(filters=48, hidden=64, skip=True), "light": dict(filters=16, hidden=16, skip=False)}


class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.floor(x)

    @staticmethod
    def backward(ctx, g):
        return g


floor = STE.apply


def qw(w):
    """Real weight -> int8 value (as float) with a straight-through gradient."""
    return floor(torch.clamp(w * 64, -127, 127) + 0.5)


def shr(a, n):
    return floor(a * 2.0 ** -n)


class QNet(nn.Module):
    """Float parameters, integer forward pass identical to nci.lstnet.IntLSTNet."""

    def __init__(self, filters, hidden, skip):
        super().__init__()
        self.filters, self.hidden, self.skip = filters, hidden, skip
        self.par = nn.ParameterDict()
        def add(name, *shape, gain=1.0):
            self.par[name.replace(".", "_")] = nn.Parameter(torch.randn(*shape) * gain / shape[0] ** 0.5)
        add("conv.w", 18, filters)
        add("out.w", hidden * (2 if skip else 1), 3)
        add("ar.w", 18, 3, gain=0.3)
        self.par["conv_b"] = nn.Parameter(torch.zeros(filters))
        self.par["out_b"] = nn.Parameter(torch.zeros(3))
        for c in ("g", "s") if skip else ("g",):
            for a in "urc":
                add(f"{c}.x{a}", filters, hidden); add(f"{c}.h{a}", hidden, hidden)
                self.par[f"{c}_b{a}"] = nn.Parameter(torch.zeros(hidden))

    def w(self, n):
        return qw(self.par[n.replace(".", "_")])

    def b(self, n):
        return floor(self.par[n.replace(".", "_")] * 32768 + 0.5)

    def gru(self, c, x, h, W):
        u = torch.clamp(shr(x @ W[c + "xu"] + h @ W[c + "hu"] + W[c + "bu"], 8) + 256, 0, 512)
        r = torch.clamp(shr(x @ W[c + "xr"] + h @ W[c + "hr"] + W[c + "br"], 8) + 256, 0, 512)
        k = torch.clamp(shr(x @ W[c + "xc"] + shr(r * h + 256, 9) @ W[c + "hc"] + W[c + "bc"], 6), -511, 511)
        return h + shr(u * (k - h) + 256, 9)

    def forward(self, q):                                # q: (T, batch, 6)
        W = {}
        cells = ("g", "s") if self.skip else ("g",)
        for c in cells:
            for a in "urc":
                W[c + "x" + a], W[c + "h" + a], W[c + "b" + a] = self.w(f"{c}.x{a}"), self.w(f"{c}.h{a}"), self.b(f"{c}.b{a}")
        cw, cb, ow, ob, aw = self.w("conv.w"), self.b("conv.b"), self.w("out.w"), self.b("out.b"), self.w("ar.w")
        T, B, _ = q.shape
        hist = q.new_zeros(B, 18); h = q.new_zeros(B, self.hidden); s = h
        ys = []
        for t in range(T):
            hist = torch.cat([q[t], hist[:, :12]], 1)
            x = torch.clamp(shr(hist @ cw + cb, 6), 0, 511)
            h = self.gru("g", x, h, W)
            f = h
            if self.skip:
                s = self.gru("s", x, s, W); f = torch.cat([h, s], 1)
            ys.append(f @ ow + hist @ aw + ob)
        return torch.stack(ys)

    def export(self):
        out = {}
        for n in ("conv.w", "out.w", "ar.w"):
            out[n] = self.w(n)
        for n in ("conv.b", "out.b"):
            out[n] = self.b(n)
        for c in ("g", "s") if self.skip else ("g",):
            for a in "urc":
                out[f"{c}.x{a}"], out[f"{c}.h{a}"], out[f"{c}.b{a}"] = self.w(f"{c}.x{a}"), self.w(f"{c}.h{a}"), self.b(f"{c}.b{a}")
        return {k: v.detach().numpy().astype(np.int8 if k.split(".")[1][0] != "b" else np.int32) for k, v in out.items()}


def dataset(lanes, steps, seed):
    raw = np.random.default_rng(seed).integers(0, 2 ** 32, (7, lanes), dtype=np.uint32)
    s = chaos.seed_states(raw)
    out = np.empty((steps, lanes, 6), np.float32)
    for _ in range(1500):
        s = chaos.step(s)
    for t in range(steps):
        out[t] = chaos.network_inputs(s).T
        s = chaos.step(s)
    return torch.from_numpy(out)


def main(name="full", iters=1500, seed=0):
    torch.manual_seed(seed)
    cfg = SIZES[name]
    net = QNet(**cfg)
    data = dataset(256, 1600, 1); val = dataset(64, 400, 2)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, 1e-4)
    t0 = time.time(); log = []
    def loss_of(d, burn=8):
        y = net(d[:-HORIZON]) / 32768
        return ((y[burn:] - d[HORIZON + burn:, :, :3] / 512) ** 2).mean()
    for it in range(iters):
        a = np.random.default_rng(it).integers(0, data.shape[0] - 48 - HORIZON)
        lanes = torch.randperm(data.shape[1])[:128]
        loss = loss_of(data[a:a + 48 + HORIZON, lanes])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if it % 250 == 0 or it == iters - 1:
            with torch.no_grad():
                v = loss_of(val).item()
            log.append((it, loss.item(), v)); print(*log[-1], flush=True)
    os.makedirs(MODELS, exist_ok=True)
    w = net.export()
    np.savez(os.path.join(MODELS, name + ".npz"), **w)
    W = Weights(w, name)
    persist = ((val[:-HORIZON, :, :3] - val[HORIZON:, :, :3]) / 512).pow(2).mean().item()
    info = dict(model=name, parameters=W.count, horizon=HORIZON, val_mse=v, val_rmse=v ** 0.5,
                persistence_rmse=persist ** 0.5, max_accumulator=W.max_accumulator(), limit=2 ** 24,
                seconds=time.time() - t0, digest=W.digest.hex(), log=log)
    json.dump(info, open(f"results/training_{name}.json", "w"), indent=1)
    print({k: v for k, v in info.items() if k != "log"})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "full", *(int(v) for v in sys.argv[2:]))
