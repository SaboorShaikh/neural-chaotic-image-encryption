"""Randomness of the keystreams with TestU01 (L'Ecuyer and Simard, 2007).

    python -m experiments.e03_randomness generate     write 256 MiB per generator
    python -m experiments.e03_randomness test         Rabbit, Alphabit and BlockAlphabit batteries

The streams of the integer generator are taken with hybrid=False, i.e. without the SHAKE-256 layer.
Requires libtestu01 (Debian/Ubuntu package libtestu01-0-dev).
"""
import ctypes, json, os, sys
import numpy as np

DIR = os.environ.get("NCI_STREAMS", "/tmp/streams")
BYTES = 1 << 28


def generate():
    from nci.keystream import Generator
    os.makedirs(DIR, exist_ok=True)
    for m in ("light", "full"):
        Generator(b"randomness" + bytes(22), m).bytes(BYTES).tofile(f"{DIR}/{m}.bin")
    # raw 16-bit network outputs, to show what the word extraction contributes
    g = Generator(b"randomness" + bytes(22), "full")
    n = (1 << 24) // (6 * g.lanes)
    np.stack([(g.advance() & 0xFFFF).astype("<u2") for _ in range(n)]).tofile(f"{DIR}/network_only.bin")
    # baseline: Z sequence of Eq. (3), one key, float LSTNet
    import torch
    from baseline import pipeline as P
    from baseline import tssdd
    a, x = P.signals(P.load_model(), P.random_key(np.random.default_rng(0)), 1 << 23)
    tssdd.standardise(a, x, 1 << 20)[0].tofile(f"{DIR}/baseline_z.bin")


def testu01(names=("light", "full", "network_only", "baseline_z")):
    lib = ctypes.CDLL("libtestu01.so", mode=ctypes.RTLD_GLOBAL)
    for f in ("RabbitFile", "AlphabitFile"):
        getattr(lib, "bbattery_" + f).argtypes = [ctypes.c_char_p, ctypes.c_double] + ([ctypes.c_int] * 2 if f == "AlphabitFile" else [])
    pv = (ctypes.c_double * 201).in_dll(lib, "bbattery_pVal")
    tn = (ctypes.c_char_p * 201).in_dll(lib, "bbattery_TestNames")
    count = ctypes.c_int.in_dll(lib, "bbattery_NTests")
    ctypes.c_int.in_dll(lib, "swrite_Basic").value = 0
    out = json.load(open("results/e03_testu01.json")) if os.path.exists("results/e03_testu01.json") else {}
    for name in names:
        path = f"{DIR}/{name}.bin"
        bits = float(min(os.path.getsize(path) * 8 // 2, 1 << 30))
        out[name] = {"bits": bits}
        for bat in ("RabbitFile", "AlphabitFile"):
            args = (path.encode(), bits) + ((0, 32) if bat == "AlphabitFile" else ())
            getattr(lib, "bbattery_" + bat)(*args)
            p = {f"{(tn[i] or b'').decode()} #{i}": pv[i] for i in range(count.value) if 0 <= pv[i] <= 1}
            sus = {k: v for k, v in p.items() if min(v, 1 - v) < 1e-3}
            fail = {k: v for k, v in p.items() if min(v, 1 - v) < 1e-10}
            out[name][bat] = dict(statistics=len(p), suspicious=sus, failures=fail, pvalues=list(p.values()))
            print(name, bat, len(p), "statistics; outside [0.001, 0.999]:", len(sus), "; failures (p < 1e-10):", len(fail), sus if len(sus) < 8 else "", flush=True)
            json.dump(out, open("results/e03_testu01.json", "w"), indent=1)


def nist_suite(names=("light", "full", "baseline_z", "network_only"), sequences=100):
    from evaluation import nist
    out = {}
    for name in names:
        data = np.fromfile(f"{DIR}/{name}.bin", np.uint8)
        s = min(sequences, len(data) // 125000)
        out[name] = nist.assess(data, s)
        bad = {k: v for k, v in out[name].items() if v["members_below"] or v["members_nonuniform"]}
        print(name, s, "sequences; tests with problems:", {k: (v["members_below"], v["members_nonuniform"], v["min_passed"], round(v["min_uniformity"], 5)) for k, v in bad.items()}, flush=True)
        json.dump(out, open("results/e03_nist.json", "w"), indent=1)


def byte_stats(names=("light", "full", "baseline_z", "network_only")):
    """Byte histogram (chi-square, 255 degrees of freedom) and lag-1 serial correlation."""
    from scipy.stats import chi2
    out = {}
    for name in names:
        d = np.fromfile(f"{DIR}/{name}.bin", np.uint8)
        c = np.bincount(d, minlength=256); e = len(d) / 256
        m, v = d.mean(dtype=np.float64), d.var(dtype=np.float64)
        B, lag = 1 << 24, 0.0
        for i in range(0, len(d) - 1, B):
            L = min(B, len(d) - 1 - i)
            lag += float(np.dot(d[i:i + L].astype(np.float64) - m, d[i + 1:i + 1 + L].astype(np.float64) - m))
        out[name] = dict(bytes=len(d), chi2=float(((c - e) ** 2 / e).sum()), chi2_p=float(chi2.sf(((c - e) ** 2 / e).sum(), 255)),
                         serial_corr=lag / ((len(d) - 1) * v))
        print(name, out[name])
    json.dump(out, open("results/e03_bytes.json", "w"), indent=1)


if __name__ == "__main__":
    {"generate": generate, "testu01": testu01, "nist": nist_suite, "bytes": byte_stats}[sys.argv[1]]()
