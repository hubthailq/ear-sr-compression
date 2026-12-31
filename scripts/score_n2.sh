#!/usr/bin/env bash
# Score the models of the repeated block n2 (every run with + in its id, all folds) together with three baselines (bicubic, 48-channel SPAN
# and DISP with published weights), on:
#   AMI      : three sizes, inputs clean, JPEG 75, JPEG 93, estimated degradation, generic degradation.
#              Each self-trained model is scored only on the test subjects of its fold (evaluate.py enforces this).
#   EarVN1.0 : test group, size 96, inputs clean, JPEG 75, JPEG 93, estimated degradation.
#   AWEx     : sizes 96 and 144, the same four input kinds. AWEx is never used for training.
# The input kind jpegmix (same distribution of JPEG levels as the estimated degradation, no blur, no noise) is added on all three sets,
# so that est and jpegmix are compared on both sides and not only on the distribution est was trained on.
# Existing files are skipped, so it is safe to call again after more runs (folds 3, 4) are added.
# Usage (from the repository root):  bash scripts/score_n2.sh
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench); RUNS (default runs);
#                        LIMIT (score the first N images only, quick try); PERCEPTUAL=0 to run without LPIPS and DISTS.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"; RUNS="${RUNS:-runs}"
P="configs/degrade_estimated.json"
PERC="--require-perceptual"; [ "${PERCEPTUAL:-1}" = "0" ] && PERC="--no-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
shopt -s nullglob
R=("$RUNS"/N2_*+*)
[ "${#R[@]}" -gt 0 ] || { echo "ERROR: no run matches $RUNS/N2_*+*" >&2; exit 1; }
echo "scoring ${#R[@]} runs"
M=(--models bicubic span_ch48 disp26)
[ -f "$BENCH/earvn/manifest.csv" ] || "$PY" scripts/build_wild.py --root data/raw/EarVN1.0 --name earvn --out "$BENCH/earvn" \
      --tiers 96 --roles splits/earvn_roles.json --role test
[ -f "$BENCH/awex_s20/manifest.csv" ] || "$PY" scripts/build_wild.py --root data/raw/awex --name awex --out "$BENCH/awex_s20" \
      --tiers 96 144 --safety 2.0
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 96 144 192 --kinds bic bicjpeg75 bicjpeg93 est generic jpegmix \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/n2" $PERC "${LIM[@]}"
"$PY" scripts/evaluate.py --bench "$BENCH/earvn" --folds none --tiers 96 --kinds bic bicjpeg75 bicjpeg93 est jpegmix \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/n2_earvn" $PERC "${LIM[@]}"
"$PY" scripts/evaluate.py --bench "$BENCH/awex_s20" --folds none --tiers 96 144 --kinds bic bicjpeg75 bicjpeg93 est jpegmix \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/n2_awex" $PERC "${LIM[@]}"
for d in n2 n2_earvn n2_awex; do echo "$RES/$d: $(ls "$RES/$d"/*.csv | wc -l | tr -d ' ') file"; done
echo "Done."
