"""Bit-exactness: every back end and every compiled C reference must give the same keystream.

The baseline (float LSTNet) is measured in e02_baseline.py.
"""
import hashlib, json, os, shutil, subprocess, sys, time
import numpy as np
from nci.keystream import keystream
from nci.lstnet import NumpyOps, TorchOps

KEY = bytes(range(32))
TARGETS = [("x86-64 GCC", "gcc", []), ("x86-64 Clang", "clang", []),
           ("AArch64 (64-bit ARM)", "aarch64-linux-gnu-gcc", ["qemu-aarch64"]),
           ("ARMv7 hard-float (32-bit)", "arm-linux-gnueabihf-gcc", ["qemu-arm"]),
           ("RISC-V 64", "riscv64-linux-gnu-gcc", ["qemu-riscv64"]),
           ("IBM Z s390x (big-endian)", "s390x-linux-gnu-gcc", ["qemu-s390x"])]


def digest(b):
    return hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()


def python_backends(model, n, lanes=256):
    import torch
    out = {}
    for name, ops in (("NumPy float32", NumpyOps()), ("NumPy float64", NumpyOps(np.float64)),
                      ("NumPy int64", NumpyOps(np.int64)), ("PyTorch float32 (2 threads)", TorchOps()),
                      ("PyTorch float64", TorchOps(dtype=torch.float64))):
        out[name] = digest(keystream(KEY, n, model, lanes, ops))
    torch.set_num_threads(1)
    out["PyTorch float32 (1 thread)"] = digest(keystream(KEY, n, model, lanes, TorchOps()))
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        out["PyTorch CUDA float32"] = digest(keystream(KEY, n, model, lanes, TorchOps("cuda")))
    return out


def c_targets(model, steps=40, lanes=256):
    subprocess.run([sys.executable, "-m", "c.export", model, "c/nci_weights.h"], check=True)  # generated, not tracked
    out = {}
    for name, cc, run in TARGETS:
        if not shutil.which(cc) or (run and not shutil.which(run[0])):
            continue
        exe = f"/tmp/nci_{cc}"
        subprocess.run([cc, "-O2", "-static", "-o", exe, "c/main.c"], check=True)
        res = subprocess.run(run + [exe, KEY.hex(), str(steps), str(lanes)], capture_output=True, check=True).stdout
        out[name] = digest(np.frombuffer(res, np.uint8))
    return out


def main():
    res = {}
    for model in ("light", "full"):
        n = 6 * 40 * 256
        ref = digest(keystream(KEY, n, model, 256))
        py, cc = python_backends(model, n), c_targets(model)
        res[model] = dict(reference=ref, python=py, c=cc, all_equal=all(v == ref for v in list(py.values()) + list(cc.values())))
        print(model, "all identical:", res[model]["all_equal"], len(py) + len(cc), "implementations")
    json.dump(res, open("results/e06_portability.json", "w"), indent=1)


if __name__ == "__main__":
    main()
