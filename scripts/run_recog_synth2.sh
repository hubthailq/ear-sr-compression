#!/usr/bin/env bash
# Synthetic probes closer to real images. Scoring only, no training.
# The first time (run_recog_synth.sh): 36 px probes downscaled from large images lost almost no accuracy (bicubic 56.8% against 60.2% for
# the large images; real small images 13.2%), leaving no room to compare methods.
# Questions fixed before the run:
#   1. Do 24 px probes (the lower end of the real images) with the measured degradation (est: blur, noise, two JPEG levels) bring the rank-1 of bicubic
#      down close to that of real images; on those probes, does fine-tuned SPAN (est) recover most of the gain seen on real images.
#   2. Is fine-tuned SPAN below bicubic on uncompressed probes because of fine-tuning on ear images in general (the bic arm is also below)
#      or because of training with compression (only the bicjpeg75 and est arms are below).
# Fixed grid: short side 24 and 36 × kind bic, bicjpeg75, est × Ear-R18, Ear-R50; methods: bicubic, published SPAN,
# SPAN fine-tuned with bic, bicjpeg75, est (5 folds per arm, pooled as in the paper). No cell is chosen or dropped by its result.
# Usage (from the repository root):  nohup bash scripts/run_recog_synth2.sh > synth2.log 2>&1 &
# Environment variables: PYTHON; RES (default results/recog_synth2); RUNS (default runs); LIMIT (N probes per subject, quick try);
#                        SHORTS, KINDS, TAGS (quick try; default is the grid above).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog_synth2}"; RUNS="${RUNS:-runs}"
P="configs/degrade_estimated.json"
read -r -a SH <<< "${SHORTS:-24 36}"
read -r -a KS <<< "${KINDS:-bic bicjpeg75 est}"
read -r -a TG <<< "${TAGS:-resnet18 resnet50}"
EARVN=(--root data/raw/EarVN1.0 --roles splits/earvn_roles.json)
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
shopt -s nullglob
R=()
for k in bic bicjpeg75 est; do
  x=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_${k}_f?)
  [ "${#x[@]}" -eq 5 ] || { echo "ERROR: 5 SPAN $k runs needed, found ${#x[@]}" >&2; exit 1; }
  R+=("${x[@]}")
done
mkdir -p "$RES"
for tag in "${TG[@]}"; do
  REC="$RUNS/RECOG_$tag/ckpt.pt"
  [ -f "$REC" ] || { echo "ERROR: $REC is missing" >&2; exit 1; }
  for s in "${SH[@]}"; do
    for k in "${KS[@]}"; do
      o="$RES/${tag}_${s}px_$k"
      "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$REC" --models bicubic span_ch48 --runs "${R[@]}" \
            --synth "$k" --synth-short "$s" --degrade-params "$P" --out "$o" ${LIM[@]+"${LIM[@]}"}
      "$PY" scripts/summarize_recog.py --in "$o" --out "${o}_summary" > /dev/null
    done
  done
done
echo "$RES: $(ls "$RES"/*/*.csv | wc -l | tr -d ' ') file"
echo "Done."
