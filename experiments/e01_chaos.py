"""Table: chaos indicators of the source systems and of the generated signals."""
import json
import numpy as np
from evaluation.chaos_tests import all_tests, lyapunov
from nci import chaos
from nci.keystream import Generator
from nci.lstnet import Weights

N, LANES = 60000, 4
DT = 2 ** -7


def integer_run(model=None):
    """Signals of the integer generator; with model=None the feedback loop is left open."""
    if model is None:
        raw = np.random.default_rng(5).integers(0, 2 ** 32, (7, LANES), dtype=np.uint32)
        s = chaos.seed_states(raw)
        for _ in range(4000):
            s = chaos.step(s)
        out = np.empty((N, 7, LANES))
        for i in range(N):
            s = chaos.step(s); out[i] = s / chaos.ONE
        return out
    g = Generator(b"chaos-test" + bytes(22), model, LANES, warmup=4000)
    return np.stack([g.advance() / 32768 for _ in range(N)]).astype(float)


def exponent(model, dims, lanes=64, rounds=1500):
    """Lyapunov exponent of the bare systems (model=None) or of the closed loop with the network."""
    g = Generator(b"twins" + bytes(27), model or "light", lanes, warmup=3000)
    g2 = Generator(b"twins" + bytes(27), model or "light", lanes, warmup=0)
    def advance(s, perturbed):
        if model is None:
            return chaos.step(s)
        k = g2 if perturbed else g
        k.s = s
        k.advance()
        return k.s
    g2.net.h, g2.net.hist, g2.net.s = g.net.h, g.net.hist, g.net.s
    return lyapunov(advance, g.s, dims, DT, rounds)


def mean(rows):
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}


def main():
    res = {}
    st = integer_run()
    res["Lorenz (integer), x"] = mean([all_tests(st[:, 0, l]) for l in range(LANES)])
    # the Chen system runs with half the step size
    res["Chen (integer), x'"] = mean([all_tests(st[:, 4, l]) for l in range(LANES)])
    for m in ("full", "light"):
        y = integer_run(m)
        res[f"Integer LSTNet ({m})"] = mean([all_tests(y[:, j, l]) for j in range(3) for l in range(LANES)])
    L = {"Lorenz (integer), x": (None, [0, 1, 2, 3]), "Chen (integer), x'": (None, [4, 5, 6]),
         "Integer LSTNet (full)": ("full", list(range(7))), "Integer LSTNet (light)": ("light", list(range(7)))}
    for k, (m, dims) in L.items():
        lam, err = exponent(m, dims)
        scale = 2 if dims[0] == 4 else 1             # the Chen system runs at half the step size
        res[k] = {"lyapunov": [lam * scale, err * scale], **res[k]}
    t = np.arange(N) * DT
    res["Control: quasi-periodic"] = mean([all_tests(np.sin(2.1 * t) + np.sin(2.1 * 2 ** 0.5 * t + p)) for p in range(2)])
    for k, v in res.items():
        print(k, {a: [round(z, 3) for z in b] for a, b in v.items()})
    json.dump(res, open("results/e01_chaos.json", "w"), indent=1)


if __name__ == "__main__":
    main()
