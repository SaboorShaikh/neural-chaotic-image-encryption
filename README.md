# NCI: bit-exact, authenticated neural-chaotic image encryption

Code and paper for **"Bit-Exact, Authenticated Neural-Chaotic Image Encryption: Cryptanalysis and
Repair of an LSTNet-Driven Two-Stage Cipher"** by Abdul Saboor and Arwa Farooq (CS7783 Advanced
Cryptography, CUST Islamabad, 2026). The paper is in [`paper/main.pdf`](paper/main.pdf).

The starting point is the scheme of Zhou *et al.*, *Multidimensional chaotic signals generation
using deep learning and its application in image encryption*, Engineering Applications of Artificial
Intelligence 156 (2025) 111017. It trains an LSTNet on the hyperchaotic Lorenz and Chen systems and
encrypts colour images with a two-stage scrambling and dynamic diffusion (TSSDD) cipher. This
repository contains:

1. **`baseline/`**: a faithful re-implementation of that scheme, plus the measurements that show
   its problems (a 3-image chosen-plaintext attack, weak fixed-key diffusion, a non-invertible bit
   rule, and floating-point keystreams that change with batch size).
2. **`nci/`**: **NCI**, our repaired and extended design:
   - integer-only Lorenz/Chen chaos and an integer LSTNet whose float32 arithmetic is provably
     exact, so keystreams are bit-identical on every device;
   - image-dependent keys (SIV with HMAC-SHA-256), a non-linear four-pass cipher, authentication,
     a tiled mode, video and 16-bit medical images;
   - an integer C reference for embedded devices.
3. **`evaluation/`, `experiments/`**: everything needed to regenerate every number and figure of
   the paper:
   - chaos indicators and our own NIST SP 800-22 implementation (all 15 tests, checked against
     Appendix B of the standard), plus TestU01;
   - image metrics, the chosen-plaintext attack and a neural known-plaintext attack;
   - portability, robustness and speed measurements.

> **Research code.** The neural-chaotic generator has no security proof. The software therefore
> XORs it with SHAKE-256 by default ("hybrid" mode), so confidentiality and integrity also rest on
> standard primitives. It is much slower than AES-GCM. Do not use it to protect real data.

## Results at a glance

| | Original scheme (measured) | NCI (proposed) |
|---|---|---|
| Chosen-plaintext attack | 99.997 % of pixels recovered with 3 chosen images | 0.34 % (chance), even with the keystream held fixed |
| NPCR, one bit changed, same key | 49.9 % on average (min 4.6 %) | 99.61 % (min 99.57 %) |
| Exact decryption | 19 of 20 images lose 1–4 bits | always |
| Same keystream on another device | no: batch size 1 changes 51.6 % of key bytes | yes: 12 implementations, 6 ISAs incl. big-endian |
| Tamper detection | none | every modification detected |
| NIST SP 800-22 (100 × 1 Mbit) | key bytes fail a χ² test | all 15 tests pass |
| TestU01 Rabbit + Alphabit | – | no failures |
| Learning attack (bit accuracy) | 0.700 | 0.534 (no-ciphertext guess: 0.533) |
| 512×512 colour image, 2 CPU cores | 39.5 s keystream (our Python) | 0.51 s (light model), 2.47 s (full) |

The light model has 1,993 parameters (int8). The full model has 44,745 parameters and follows the
LSTNet hyper-parameters of the original paper.

## Desktop app (double-click)

On Windows, double-click **`Start NCI.bat`**. The first time, it installs numpy and Pillow
(about a minute, needs internet), then opens the app. On other systems run `python nci_app.pyw`.

**GPU (optional, NVIDIA):** double-click **`Enable GPU.bat`** once. It installs PyTorch with CUDA
(about 2.5 GB). After that the app finds the card and ticks "Use the GPU". On the GPU the whole
keystream generator (integer chaos and the integer LSTNet) runs on the card with 16,384 lanes; it
gives exactly the same bytes as the CPU version for the same lane count, and the file header records
the lanes, so a file made on the GPU still decrypts on any computer.

In the app you can open an image (or the sample photo), encrypt it with the light or full model,
save and open `.nci` files, decrypt with a key, and run the security checks (one-bit change,
tampered file, wrong key). Keys are 32-byte `.key` files, the same format as `python -m nci keygen`.
Python 3.9 or newer from python.org is needed; it already includes tkinter.

The sample photo, `samples/astronaut.png`, is a NASA portrait of Eileen Collins (public domain),
as shipped with scikit-image.

## Quick demo (5 minutes)

```bash
pip install numpy scikit-image matplotlib
python demo.py                  # built-in test photo
python demo.py my_photo.png     # or your own image
```

It encrypts the image, decrypts it, checks that the result is identical, measures NPCR with the
same key, and shows that a tampered file and a wrong key are rejected. It also saves
`demo_output.png` (plain, cipher, decrypted side by side).

## Install

```bash
git clone https://github.com/SaboorShaikh/neural-chaotic-image-encryption
cd neural-chaotic-image-encryption
pip install -e .            # the cipher itself needs only NumPy
pip install -r requirements.txt   # experiments, training, the baseline and the tests
```

## Use

```bash
python -m nci keygen my.key
python -m nci encrypt photo.png photo.nci my.key --model light     # or --model full
python -m nci decrypt photo.nci photo_out.png my.key
python -m nci info photo.nci
python -m nci encrypt scan.dcm scan.nci my.key --tile 64           # tiled: damage stays local
```

```python
import numpy as np
from nci import container
key = container.new_key()
img = np.zeros((256, 256, 3), np.uint8)
blob = container.encrypt(img, key, "light")          # authenticated, image-dependent keystream
assert (container.decrypt(blob, key) == img).all()   # raises AuthenticationError if modified
```

Any NumPy array of 8- or 16-bit integers works: grey or colour images, video frames
(`container.encrypt_many`) and DICOM pixel data. The file format is specified in
[`docs/SPECIFICATION.md`](docs/SPECIFICATION.md).

## Tests

```bash
python -m pytest -q
```

The tests check:
- known-answer keystream and ciphertext digests (the CI runs them on Linux, Windows and macOS on
  ARM);
- that all numerical back ends agree, and that the C reference produces the same keystream;
- round trips of several shapes and data types, avalanche, nonce and tamper handling, and tiles;
- that our NIST implementation reproduces every P-value of SP 800-22 Appendix B;
- the baseline and its chosen-plaintext attack.

## Reproduce the paper

`./reproduce.sh` runs every step: data download, training, experiments e01–e10, figures and the
paper. This takes about 3 hours on 2 CPU cores. Each step can also be run on its own:

| Script | What it measures | Output |
|---|---|---|
| `experiments/e01_chaos.py` | Lyapunov exponent, 0–1 test, permutation and sample entropy, correlation dimension | `results/e01_chaos.json` |
| `experiments/e02_baseline.py` | lossy decryption, portability, fixed-key NPCR, key sensitivity, CPA, speed of the original | `results/e02_baseline.json` |
| `experiments/e03_randomness.py` | NIST SP 800-22, TestU01, byte statistics | `results/e03_*.json` |
| `experiments/e04_image_metrics.py` | entropy, χ², correlation, NPCR/UACI, wrong key (USC-SIPI, Kodak, BSDS500) | `results/e04_image_metrics.json` |
| `experiments/e05_learning_attack.py` | neural known-plaintext attack | `results/e05_learning_attack.json` |
| `experiments/e06_portability.py` | keystream digests across back ends and CPU architectures | `results/e06_portability.json` |
| `experiments/e07_speed.py` | run times, AES/ChaCha20 reference, C reference, Cortex-M4 size | `results/e07_speed.json` |
| `experiments/e08_robustness.py` | cropping and noise, whole-image vs tiled mode | `results/e08_robustness.json` |
| `experiments/e09_video_medical.py` | video sequences, 16-bit CT/MR | `results/e09_video_medical.json` |
| `experiments/e10_cpa_proposed.py` | the chosen-plaintext attack against both schemes | `results/e10_cpa.json` |
| `paper/make_numbers.py` | turns the JSON files into the paper's numbers and tables | `paper/generated/` |

Optional tools:
- TestU01 is loaded through ctypes from `libtestu01.so` (Debian/Ubuntu package `libtestu01-0-dev`).
- The cross-architecture checks use `aarch64-linux-gnu-gcc`, `arm-linux-gnueabihf-gcc`,
  `riscv64-linux-gnu-gcc` and `s390x-linux-gnu-gcc` with `qemu-user`.
- The Cortex-M4 size check uses `arm-none-eabi-gcc`.

All our numbers were measured on a 2-vCPU cloud VM without a GPU. The PyTorch back end runs on
CUDA (exactness follows from Lemma 1 of the paper) but we have not timed it.

## Layout

```
nci/          the proposed cipher (chaos.py, lstnet.py, keystream.py, cipher.py, container.py, cli.py)
nci/models/   trained int8 weights (light.npz, full.npz)
training/     quantisation-aware training of the integer LSTNet
baseline/     faithful re-implementation of Zhou et al. (2025) and the chosen-plaintext attack
c/            integer-only C reference (one lane at a time) and test harness
evaluation/   NIST SP 800-22, chaos indicators, image metrics, test-image loaders
experiments/  e01–e10 and figures
results/      the JSON results used in the paper
paper/        LaTeX source, figures and main.pdf
docs/         format specification
presentation/ our course presentation of the original paper (slides, script)
```

## Data

The test images (USC-SIPI, Kodak, BSDS500) are not redistributed. `python -m data.download`
fetches them into `data/cache/`. Please respect each database's terms of use. The DICOM samples
come with `pydicom`. We excluded USC-SIPI 4.2.02 and 4.2.04.

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the original scheme (DOI
10.1016/j.engappai.2025.111017).

## Licence

MIT, see [`LICENSE`](LICENSE).
