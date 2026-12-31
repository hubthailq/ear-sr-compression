#!/usr/bin/env bash
# Isolate the compression condition of the identification part. Scoring only, no training.
# Question fixed before the run: on the same subjects and images of EarVN1.0, does the rank-1 gain of fine-tuned SPAN (measured
# degradation) over bicubic appear when the small probes are NOT compressed, or only when they are (JPEG 93, 75)?
# Probes: the half of the large images not used for enrolment (as ref_large), downscaled to short side 144 and degraded ×4 into 36 px images
# (the median short side of real small images is 37). Enrolment images and recognisers (Ear-R18, Ear-R50) as in the paper.
# Methods: bicubic, published SPAN, fine-tuned SPAN (5 folds, pooled as in the paper).
# Usage (from the repository root):  bash scripts/run_recog_synth.sh
# Environment variables: PYTHON; RES (default results/recog_synth); RUNS (default runs); LIMIT (N probes per subject, quick try).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog_synth}"; RUNS="${RUNS:-runs}"
EARVN=(--root data/raw/EarVN1.0 --roles splits/earvn_roles.json)
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
shopt -s nullglob
EST=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f?)
[ "${#EST[@]}" -eq 5 ] || { echo "ERROR: 5 SPAN est runs needed, found ${#EST[@]}" >&2; exit 1; }
mkdir -p "$RES"
for tag in resnet18 resnet50; do
  REC="$RUNS/RECOG_$tag/ckpt.pt"
  [ -f "$REC" ] || { echo "ERROR: $REC is missing" >&2; exit 1; }
  for k in bic bicjpeg93 bicjpeg75; do
    "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$REC" --models bicubic span_ch48 --runs "${EST[@]}" \
          --synth "$k" --synth-short 36 --out "$RES/${tag}_$k" ${LIM[@]+"${LIM[@]}"}
    "$PY" scripts/summarize_recog.py --in "$RES/${tag}_$k" --out "$RES/${tag}_${k}_summary" > /dev/null
  done
done
echo "$RES: $(ls "$RES"/*/*.csv | wc -l | tr -d ' ') file"
echo "Done."
