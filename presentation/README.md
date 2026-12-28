# Course presentation (CS7783, CUST)

Our in-class review of Zhou *et al.* (2025), given before this implementation was built. Its
"future work" slides list the improvements that this repository now implements.

| File | Content |
|---|---|
| `slides.html` | interactive slides (open in a browser) |
| `slides.pptx` | the same slides as PowerPoint |
| `script.docx` | speaker script (Abdul Saboor and Arwa Farooq) |

| Promised in the presentation | Where it is now |
|---|---|
| Bit-exact keys with a fixed-point / quantised LSTNet | `nci/chaos.py`, `nci/lstnet.py`, `training/train_int.py`; paper Sec. V-A/B |
| Image-dependent keys from a hash of the image | `nci/container.py` (HMAC-SHA-256 synthetic IV); paper Sec. V-D |
| Deep-learning attack on plain/cipher pairs | `experiments/e05_learning_attack.py`; paper Sec. VII-E |
| Video and medical images | `nci/container.py` (`encrypt_many`, 16-bit), `experiments/e09_video_medical.py` |
| Lightweight model for IoT | `nci/models/light.npz`, `c/nci_ref.c` (Cortex-M4 size in `results/e07_speed.json`) |
| Full 15-test NIST suite | `evaluation/nist.py`, `experiments/e03_randomness.py` |
| GPU speed-up | PyTorch back end runs on CUDA (`nci/lstnet.py`, `TorchOps`); not timed |
