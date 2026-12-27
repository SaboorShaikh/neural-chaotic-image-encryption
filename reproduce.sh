#!/usr/bin/env bash
# Regenerates every result, figure and the paper.  About 3 hours on 2 CPU cores (most of it the
# learning attack, e05).  Each step writes results/<name>.json; steps can be run on their own.
set -euo pipefail
python -m data.download                         # USC-SIPI, Kodak, BSDS500 -> data/cache (DICOM samples ship with pydicom)
python -m baseline.train                        # LSTNet of Zhou et al. (float) -> baseline/lstnet_float.pt
python -m training.train_int light              # integer LSTNet models -> nci/models/*.npz
python -m training.train_int full
python -m experiments.e01_chaos                 # Lyapunov, 0-1 test, PE, SampEn, CD
python -m experiments.e02_baseline              # analysis of the original scheme
python -m experiments.e03_randomness generate   # 100 x 1 Mbit and 2^30-bit streams in /tmp/streams
python -m experiments.e03_randomness nist       # NIST SP 800-22 (all 15 tests)
python -m experiments.e03_randomness testu01    # needs libtestu01 (see README)
python -m experiments.e03_randomness bytes
python -m experiments.e04_image_metrics light/sipi full/sipi light/kodak full/kodak light/bsds baseline
python -m experiments.e05_learning_attack       # known-plaintext MLP attack (long)
python -m experiments.e06_portability           # C cross-builds need gcc/clang cross compilers + qemu-user
python -m experiments.e07_speed                 # run on an idle machine
python -m experiments.e08_robustness
python -m experiments.e09_video_medical
python -m experiments.e10_cpa_proposed
python -m experiments.figures
python paper/make_numbers.py
(cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main)
