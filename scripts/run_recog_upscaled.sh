#!/usr/bin/env bash
# Recognisers trained on upscaled images.
# Question: does the rank-1 gain of fine-tuned SPAN over bicubic remain when each method has a recogniser trained on
# images upscaled by itself (in face SR, gains of this kind usually shrink)?
# Recipe fixed in advance, without search: exactly the ResNet-18 of the paper (30 epochs, lr 3e-4, seed 0, same training subjects, same monitoring
# images), only adding REAL SMALL images (short side 24..48) of the training subjects themselves, upscaled ×4 with that method.
# Three methods: bicubic, published SPAN, fine-tuned SPAN (est; training images split evenly over the 5 fold models, all 5 folds scored and
# pooled as in the paper). Each recogniser scores its own method only, on
# EarVN1.0 (test, viewer) and AWEx. Compare with the large-image-only recognisers: results/recog/resnet18 and awex_resnet18.
# Usage (from the repository root):  bash scripts/run_recog_upscaled.sh        (about 1 to 2 hours on a GPU, estimated)
# The same recipe for the four compression-aware upscaling methods:
#   METHODS="bsrnet realesrnet fbcnn_span_ch48 rrdb_est" bash scripts/run_recog_upscaled.sh
#   (rrdb_est = the 5 runs REV_rrdb-*_est_f?, pooled as SPAN est). Recipe fixed, no search; report what comes out.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog_up}"; RUNS="${RUNS:-runs}"
EARVN=(--root data/raw/EarVN1.0 --roles splits/earvn_roles.json)
AWEX=(--root data/raw/awex)
shopt -s nullglob
read -r -a MS <<< "${METHODS:-bicubic span_ch48 est}"
EST=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f?)
RRDB=("$RUNS"/REV_rrdb-zero+xearvn_pub_rand_x4_hrall_est_f?)
for m in "${MS[@]}"; do
  case "$m" in
    est) [ "${#EST[@]}" -eq 5 ] || { echo "ERROR: 5 SPAN est runs needed, found ${#EST[@]}" >&2; exit 1; };;
    rrdb_est) [ "${#RRDB[@]}" -eq 5 ] || { echo "ERROR: 5 RRDB est runs needed, found ${#RRDB[@]}" >&2; exit 1; };;
  esac
done
mkdir -p "$RES"
for m in "${MS[@]}"; do
  case "$m" in
    est) SRC=(--sr-run "${EST[@]}"); EV=(--models --runs "${EST[@]}");;
    rrdb_est) SRC=(--sr-run "${RRDB[@]}"); EV=(--models --runs "${RRDB[@]}");;
    *) SRC=(--sr-model "$m"); EV=(--models "$m");;
  esac
  CK="$RUNS/RECOG_resnet18_up-$m"
  [ -f "$CK/ckpt.pt" ] || "$PY" scripts/train_recognizer.py "${EARVN[@]}" --arch resnet18 "${SRC[@]}" --out "$CK"
  cp "$CK/train_log.json" "$RES/train_log_$m.json"
  "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$CK/ckpt.pt" "${EV[@]}" --out "$RES/earvn_$m"
  "$PY" scripts/recog_eval.py "${AWEX[@]}" --recognizer "$CK/ckpt.pt" "${EV[@]}" --out "$RES/awex_$m"
done
echo "$RES: $(ls "$RES"/*/*.csv | wc -l | tr -d ' ') file"
echo "Done."
