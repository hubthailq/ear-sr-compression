#!/usr/bin/env bash
# Control of the degradation order. Scoring only, no training.
# AMI, 36 px input (ground truth 144), all subjects; 16 published models, bicubic, and fine-tuned SPAN (est, JPEG 75; 5 folds,
# each model scores only the test subjects of its own fold). Input kinds (earsr/degrade/pipelines.py):
#   bicjpeg75, bicjpeg93      : as in the paper (downscale then compress, block grid aligned with the image, 4:2:0 chroma)
#   bicjpeg75c444             : as above without chroma subsampling
#   shiftjpeg75, shiftjpeg93  : block grid offset 1..7 px from the image (a crop of a compressed image)
#   dbljpeg93to75             : compressed at 93 off grid, cropped, then saved again at 75
#   jpeg75bic                 : the large image compressed first, downscaled afterwards
# Usage (from the repository root):  bash scripts/run_order_control.sh        (about 20 to 40 minutes on a GPU, estimated)
# Environment variables: PYTHON; RES (default results); RUNS (default runs); LIMIT (try N images); NORUNS=1 skips the fine-tuned models.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; RUNS="${RUNS:-runs}"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
K=(bicjpeg75 bicjpeg93 bicjpeg75c444 shiftjpeg75 shiftjpeg93 dbljpeg93to75 jpeg75bic)
M=(bicubic span_ch48 span_ch28 span_ch26 rlfn efdn safmnpp smfan msrresnet edsr_baseline swinir_light rrdb_psnr
   pds26 pkdsr26 dscf26 disp26 errn26)
"$PY" scripts/evaluate.py --bench data/bench/ami --tiers 144 --kinds "${K[@]}" --models "${M[@]}" \
      --out "$RES/order" --no-perceptual ${LIM[@]+"${LIM[@]}"}
if [ "${NORUNS:-0}" != "1" ]; then
  shopt -s nullglob
  R=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f? "$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_bicjpeg75_f?)
  [ "${#R[@]}" -eq 10 ] || { echo "ERROR: 10 SPAN runs needed (est and bicjpeg75, 5 folds), found ${#R[@]}" >&2; exit 1; }
  "$PY" scripts/evaluate.py --bench data/bench/ami --tiers 144 --kinds "${K[@]}" --models --runs "${R[@]}" \
        --out "$RES/order" --no-perceptual ${LIM[@]+"${LIM[@]}"}
fi
echo "$RES/order: $(ls "$RES/order"/*.csv | wc -l | tr -d ' ') files (complete is 189)"
echo "Done."
