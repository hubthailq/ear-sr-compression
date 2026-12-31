#!/usr/bin/env bash
# Error of bicubic interpolation on DIV2K at JPEG levels below 60 (30, 40, 50). Bicubic only, no SR model needed:
# used to extend the E_c/E_i curve of DIV2K for the leave-one-image-set-out test.
# Usage (from the repository root, needs data/raw/DIV2K_valid_HR):  bash scripts/run_div2k_lowq.sh
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"
T=(96 144 192 384 768)
"$PY" scripts/build_wild.py --root data/raw/DIV2K_valid_HR --name div2k --out "$BENCH/div2k" --tiers "${T[@]}" \
      --safety 1.05 --subject-per-image
"$PY" scripts/evaluate.py --bench "$BENCH/div2k" --folds none --tiers "${T[@]}" --kinds bicjpeg50 bicjpeg40 bicjpeg30 \
      --models bicubic --out "$RES/t2_div2k_lowq" --no-perceptual
