"""Train the float LSTNet of the original scheme (Table 1: Adam, learning rate 0.001)."""
import json, sys, time
import numpy as np
import torch
from .lstnet import LSTNet
from .pipeline import windows, random_key, MODEL
from .chaos import trajectories


def main(epochs=20, n=40000, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    st = trajectories(random_key(rng), n)
    x, y = windows(st)
    cut = int(0.8 * len(x))
    X, Y = torch.from_numpy(x[:cut]), torch.from_numpy(y[:cut])
    Xv, Yv = torch.from_numpy(x[cut:]), torch.from_numpy(y[cut:])
    net = LSTNet()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(cut)
        for i in range(0, cut, 256):
            j = perm[i:i + 256]
            loss = ((net(X[j]) - Y[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            val = ((net(Xv) - Yv) ** 2).mean().item()
        print(ep, loss.item(), val, flush=True)
    torch.save(net.state_dict(), MODEL)
    info = dict(params=sum(p.numel() for p in net.parameters()), epochs=epochs, samples=cut,
                val_mse=val, val_rmse=val ** 0.5, seconds=time.time() - t0)
    json.dump(info, open("results/baseline_training.json", "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main(*(int(v) for v in sys.argv[1:]))
