"""Extension to video (USC-SIPI sequences) and 16-bit medical images (pydicom test data)."""
import json, os, time
import numpy as np
from nci import container, cipher
from evaluation import images, metrics

KEY = bytes(range(32))


def video(prefix, model):
    frames = images.sequence(prefix)
    t = time.perf_counter()
    blobs = container.encrypt_many(list(frames), KEY, model, extras=[{"frame": i} for i in range(len(frames))])
    te = time.perf_counter() - t
    t = time.perf_counter()
    dec = [container.decrypt(b, KEY) for b in blobs]
    td = time.perf_counter() - t
    c = np.stack([container.cipher_view(b) for b in blobs]).astype(np.float64)
    f = frames.astype(np.float64)
    corr = lambda a: float(np.mean([np.corrcoef(a[i].ravel(), a[i + 1].ravel())[0, 1] for i in range(len(a) - 1)]))
    same = container.encrypt_many([frames[0], frames[0]], KEY, model)
    return dict(frames=len(frames), size=list(frames.shape[1:]), encrypt_fps=len(frames) / te, decrypt_fps=len(frames) / td,
                lossless=all((d == x).all() for d, x in zip(dec, frames)),
                plain_interframe_corr=corr(f), cipher_interframe_corr=corr(c),
                cipher_entropy=float(np.mean([metrics.entropy(x.astype(np.uint8)) for x in c])),
                repeated_frame_npcr=metrics.npcr(container.cipher_view(same[0]), container.cipher_view(same[1])))


def medical(name):
    import pydicom
    from pydicom.data import get_testdata_file
    ds = pydicom.dcmread(get_testdata_file(name))
    a = ds.pixel_array
    blob = container.encrypt(a, KEY, "light")
    c = container.cipher_view(blob)
    ks = cipher.session_keystream(bytes(32), a.nbytes, "light", hybrid=False)
    j = a.copy(); j[a.shape[0] // 2, a.shape[1] // 2] ^= 1
    e1 = cipher.encrypt_bytes(np.frombuffer(a.tobytes(), np.uint8), ks).view("<i2")
    e2 = cipher.encrypt_bytes(np.frombuffer(j.tobytes(), np.uint8), ks).view("<i2")
    cu = c.view(np.uint16).astype(np.float64)
    return dict(modality=str(ds.Modality), shape=list(a.shape), dtype=str(a.dtype), value_range=[int(a.min()), int(a.max())],
                lossless=bool((container.decrypt(blob, KEY) == a).all()),
                plain_byte_entropy=metrics.entropy(np.frombuffer(a.tobytes(), np.uint8)),
                cipher_byte_entropy=metrics.entropy(np.frombuffer(c.tobytes(), np.uint8)),
                plain_corr_h=metrics.correlation(a.astype(np.float64))[0], cipher_corr_h=metrics.correlation(cu)[0],
                npcr_16bit_fixed_keystream=float(100 * (e1 != e2).mean()))


def main():
    out = {"video": {}, "medical": {}}
    for prefix, model in (("6.2.", "light"), ("6.2.", "full"), ("motion", "light")):
        out["video"][f"{prefix}* / {model}"] = video(prefix, model)
        print(prefix, model, out["video"][f"{prefix}* / {model}"], flush=True)
    for name in ("CT_small.dcm", "MR_small.dcm"):
        out["medical"][name] = medical(name)
        print(name, out["medical"][name], flush=True)
    json.dump(out, open("results/e09_video_medical.json", "w"), indent=1)


if __name__ == "__main__":
    main()
