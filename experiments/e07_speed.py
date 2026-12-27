"""Run time on this machine (2 vCPU Intel Xeon @ 2.3 GHz, no GPU) and embedded footprint."""
import json, os, platform, shutil, subprocess, sys, time
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from nci import container, cipher
from evaluation import images

KEY = bytes(range(32))


def best(f, k=3):
    ts = []
    for _ in range(k):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return min(ts)


def main():
    sizes = {"256x256": images.sipi("4.1.01"), "512x512": images.sipi("4.2.03"),
             "768x512": images.kodak()["kodak-01"], "1024x1024": np.tile(images.sipi("4.2.03"), (2, 2, 1))}
    out = {"machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}", "images": {}}
    for name, img in sizes.items():
        row = {}
        for model in ("light", "full"):
            for hybrid in (False, True):
                k = f"{model}{'+shake' if hybrid else ''}"
                blob = container.encrypt(img, KEY, model, hybrid)
                row[k] = dict(encrypt=best(lambda: container.encrypt(img, KEY, model, hybrid), 2),
                              decrypt=best(lambda: container.decrypt(blob, KEY), 2))
        ks = cipher.session_keystream(bytes(32), img.size, "light", hybrid=False)
        row["cipher stages only"] = dict(encrypt=best(lambda: cipher.encrypt_bytes(img.ravel(), ks)),
                                         decrypt=best(lambda: cipher.decrypt_bytes(cipher.encrypt_bytes(img.ravel(), ks), ks, img.size)))
        raw, nonce = img.tobytes(), os.urandom(12)
        for nm, alg in (("AES-256-GCM", AESGCM(KEY)), ("ChaCha20-Poly1305", ChaCha20Poly1305(KEY))):
            ct = alg.encrypt(nonce, raw, None)
            row[nm] = dict(encrypt=best(lambda: alg.encrypt(nonce, raw, None)), decrypt=best(lambda: alg.decrypt(nonce, ct, None)))
        out["images"][name] = row
        print(name, {k: round(v["encrypt"], 4) for k, v in row.items()}, flush=True)
    # C reference: single-core keystream throughput and size for a Cortex-M4
    c = {}
    for model in ("light", "full"):
        subprocess.run([sys.executable, "-m", "c.export", model, "c/nci_weights.h"], check=True)  # generated, not tracked
        subprocess.run(["gcc", "-O3", "-march=native", "-o", "/tmp/nci_fast", "c/main.c"], check=True)
        steps, lanes = 400, 1024
        t = time.perf_counter()
        subprocess.run(["/tmp/nci_fast", KEY.hex(), str(steps), str(lanes)], stdout=subprocess.DEVNULL, check=True)
        dt = time.perf_counter() - t
        c[model] = dict(bytes_per_second=6 * steps * lanes / dt)
        if shutil.which("arm-none-eabi-gcc"):
            subprocess.run(["arm-none-eabi-gcc", "-Os", "-mcpu=cortex-m4", "-mthumb", "-c", "-o", "/tmp/nci_m4.o", "c/nci_ref.c"], check=True)
            sz = subprocess.run(["arm-none-eabi-size", "-A", "/tmp/nci_m4.o"], capture_output=True, text=True).stdout
            sec = {l.split()[0]: int(l.split()[1]) for l in sz.splitlines() if l.startswith(".")}
            c[model].update(cortex_m4_text=sec.get(".text", 0), cortex_m4_rodata=sum(v for k, v in sec.items() if k.startswith(".rodata")))
        src = f'#include "{os.getcwd()}/c/nci_ref.c"\n#include <stdio.h>\nint main(void){{printf("%zu", sizeof(nci_lane)); return 0;}}\n'
        subprocess.run(["gcc", "-x", "c", "-I", "c", "-", "-o", "/tmp/sz"], input=src, text=True, check=True)
        c[model]["ram_per_lane_bytes"] = int(subprocess.run(["/tmp/sz"], capture_output=True, text=True).stdout)
        print(model, c[model], flush=True)
    out["c_reference"] = c
    json.dump(out, open("results/e07_speed.json", "w"), indent=1)


if __name__ == "__main__":
    main()
