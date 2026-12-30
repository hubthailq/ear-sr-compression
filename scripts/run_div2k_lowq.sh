#!/usr/bin/env bash
# Sai số của nội suy bicubic trên DIV2K ở các mức JPEG thấp hơn 60 (30, 40, 50). Chỉ bicubic, không cần mô hình SR:
# dùng để nối dài đường E_c/E_i của DIV2K cho phép thử giữ lại từng bộ ảnh.
# Dùng (từ gốc repo, cần data/raw/DIV2K_valid_HR):  bash scripts/run_div2k_lowq.sh
# Biến môi trường: PYTHON; RES (mặc định results); BENCH (mặc định data/bench).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"
T=(96 144 192 384 768)
"$PY" scripts/build_wild.py --root data/raw/DIV2K_valid_HR --name div2k --out "$BENCH/div2k" --tiers "${T[@]}" \
      --safety 1.05 --subject-per-image
"$PY" scripts/evaluate.py --bench "$BENCH/div2k" --folds none --tiers "${T[@]}" --kinds bicjpeg50 bicjpeg40 bicjpeg30 \
      --models bicubic --out "$RES/t2_div2k_lowq" --no-perceptual
