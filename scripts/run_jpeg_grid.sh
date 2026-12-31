#!/usr/bin/env bash
# A dense grid of JPEG levels. Scoring only, no training.
# Question: where the gain over bicubic changes sign when measured directly, instead of interpolating between 85 and 93.
#   AMI      : add JPEG 80, 83, 87, 89, 91, 95, 97 at three sizes (96, 144, 192), 16 published models and bicubic      -> results/t2
#              and the fine-tuned SPAN est arm (5 folds, each model on the test subjects of its own fold)             -> results/n2
#   EarVN1.0 : add JPEG 85 and 60 (size 96)                                                                           -> results/t2_earvn
#   AWEx     : add JPEG 85 and 60 (sizes 96 and 144)                                                                  -> results/t2_awex
# Same images and seeds as the existing levels, so results pair with the earlier ones. Existing files are skipped.
# LPIPS and DISTS are not computed (the analysis uses PSNR only); set PERCEPTUAL=1 to compute them.
# Usage (from the repository root):  nohup bash scripts/run_jpeg_grid.sh > jpeg_grid.log 2>&1 &
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench); RUNS (default runs);
#                        LIMIT (score the first N images only, quick try); AMI_Q, WILD_Q (change the level lists, quick try); FT=0 skips fine-tuned SPAN;
#                        AMI_TIERS (default "96 144 192"; on a machine without size 192 set "96 144" for a try).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"; RUNS="${RUNS:-runs}"
PERC="--no-perceptual"; [ "${PERCEPTUAL:-0}" = "1" ] && PERC="--require-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
read -r -a AQ <<< "${AMI_Q:-80 83 87 89 91 95 97}"
read -r -a WQ <<< "${WILD_Q:-85 60}"
read -r -a AT <<< "${AMI_TIERS:-96 144 192}"
AK=(); for q in "${AQ[@]}"; do AK+=("bicjpeg$q"); done
WK=(); for q in "${WQ[@]}"; do WK+=("bicjpeg$q"); done
M=(--models bicubic span_ch48 span_ch28 span_ch26 rlfn efdn safmnpp smfan msrresnet edsr_baseline swinir_light rrdb_psnr \
            pds26 pkdsr26 dscf26 disp26 errn26)
for d in "$BENCH/ami" "$BENCH/earvn" "$BENCH/awex_s20"; do
  [ -f "$d/manifest.csv" ] || { echo "ERROR: $d/manifest.csv is missing (run the benchmark build scripts again first)" >&2; exit 1; }
done

echo "== AMI, levels ${AQ[*]}"
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers "${AT[@]}" --kinds "${AK[@]}" "${M[@]}" \
      --out "$RES/t2" $PERC ${LIM[@]+"${LIM[@]}"}
if [ "${FT:-1}" = "1" ]; then
  shopt -s nullglob
  R=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f?)
  [ "${#R[@]}" -eq 5 ] || { echo "ERROR: 5 SPAN est runs needed, found ${#R[@]}" >&2; exit 1; }
  echo "== AMI, fine-tuned SPAN (est), levels ${AQ[*]}"
  "$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers "${AT[@]}" --kinds "${AK[@]}" --models bicubic span_ch48 \
        --runs "${R[@]}" --out "$RES/n2" $PERC ${LIM[@]+"${LIM[@]}"}
fi
echo "== EarVN1.0, levels ${WQ[*]}"
"$PY" scripts/evaluate.py --bench "$BENCH/earvn" --folds none --tiers 96 --kinds "${WK[@]}" "${M[@]}" \
      --out "$RES/t2_earvn" $PERC ${LIM[@]+"${LIM[@]}"}
echo "== AWEx, levels ${WQ[*]}"
"$PY" scripts/evaluate.py --bench "$BENCH/awex_s20" --folds none --tiers 96 144 --kinds "${WK[@]}" "${M[@]}" \
      --out "$RES/t2_awex" $PERC ${LIM[@]+"${LIM[@]}"}
for d in t2 t2_earvn t2_awex; do
  echo "$RES/$d: $(ls "$RES/$d" | grep -cE "bicjpeg($(IFS='|'; echo "${AQ[*]}|${WQ[*]}"))\.csv$") files at the new levels"
done
echo "Done."
