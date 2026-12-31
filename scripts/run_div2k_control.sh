#!/usr/bin/env bash
# Control on natural images: is the threshold "below bicubic on compressed inputs" a property of ear images, of small
# image size, or of compression in general? Scores models with published weights only; no training, no added model.
#   Images: DIV2K valid (100 images), whole images downscaled to short side 96, 144, 192, 384, 768 px, i.e. inputs of 24, 36, 48, 96, 192 px at ×4.
#   Inputs: bicubic, JPEG 93, 85, 75, 60 (the levels already used on AMI).
# Output: results/t2_div2k/ and results/t2_div2k_summary/ (same format as results/t2_summary/ of AMI).
# Reading the result: if only small images fall below bicubic, there is a further finding about image size; if large images fall too,
# the threshold belongs to compression and the part specific to ear images is the identification measurement. Both outcomes are reported.
# Usage (from the repository root):  bash scripts/run_div2k_control.sh
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench); LIMIT; PERCEPTUAL=0; MODELS; TIERS.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"
PERC="--require-perceptual"; [ "${PERCEPTUAL:-1}" = "0" ] && PERC="--no-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
read -r -a T <<< "${TIERS:-96 144 192 384 768}"
# the 16 PSNR-oriented models with distinct weights (the same list as the table of the paper) and the bicubic baseline
read -r -a M <<< "${MODELS:-bicubic span_ch48 span_ch28 span_ch26 rlfn efdn safmnpp smfan msrresnet edsr_baseline swinir_light rrdb_psnr pds26 pkdsr26 dscf26 disp26 errn26}"
[ -d data/raw/DIV2K_valid_HR ] || { echo "ERROR: data/raw/DIV2K_valid_HR is missing" >&2; exit 1; }
# safety margin 1.05: the smallest DIV2K valid image has a short side of 816 px, just enough for size 768; originals are uncompressed PNG
"$PY" scripts/build_wild.py --root data/raw/DIV2K_valid_HR --name div2k --out "$BENCH/div2k" --tiers "${T[@]}" \
      --safety 1.05 --subject-per-image
"$PY" scripts/evaluate.py --bench "$BENCH/div2k" --folds none --tiers "${T[@]}" \
      --kinds bic bicjpeg93 bicjpeg85 bicjpeg75 bicjpeg60 --models "${M[@]}" --out "$RES/t2_div2k" $PERC "${LIM[@]}"
"$PY" scripts/summarize_t2.py --in "$RES/t2_div2k" --out "$RES/t2_div2k_summary" > /dev/null
echo "$RES/t2_div2k: $(ls "$RES/t2_div2k"/*.csv | wc -l | tr -d ' ') file"
echo "Done. See: $RES/t2_div2k_summary/T2_summary.md"
