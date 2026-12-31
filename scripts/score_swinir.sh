#!/usr/bin/env bash
# Score the fine-tuned SwinIR-light runs together with bicubic and
# SwinIR-light with published weights, on the same inputs as SPAN and RRDB:
#   AMI      : three sizes; clean, JPEG 93, 85, 75, measured degradation (each run only on the test subjects of its fold) -> results/swin
#   EarVN1.0 : test group, size 96; clean, JPEG 93, 75, measured degradation                                             -> results/swin_earvn
#   AWEx     : sizes 96 and 144; the same four input kinds                                                                -> results/swin_awex
# Run after jobs/swinir.txt has finished. Existing files are skipped.
# Usage (from the repository root):  nohup bash scripts/score_swinir.sh > swinir_score.log 2>&1 &
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench); RUNS (default runs);
#                        LIMIT (score the first N images only, quick try); PERCEPTUAL=0 to run without LPIPS and DISTS.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"; RUNS="${RUNS:-runs}"
P="configs/degrade_estimated.json"
PERC="--require-perceptual"; [ "${PERCEPTUAL:-1}" = "0" ] && PERC="--no-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
shopt -s nullglob
R=("$RUNS"/SWIN_swinir-*)
[ "${#R[@]}" -gt 0 ] || { echo "ERROR: no run matches $RUNS/SWIN_swinir-*" >&2; exit 1; }
echo "scoring ${#R[@]} runs: $(for r in "${R[@]}"; do basename "$r"; done | tr '\n' ' ')"
M=(--models bicubic swinir_light)
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 96 144 192 --kinds bic bicjpeg93 bicjpeg85 bicjpeg75 est \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/swin" $PERC ${LIM[@]+"${LIM[@]}"}
"$PY" scripts/evaluate.py --bench "$BENCH/earvn" --folds none --tiers 96 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/swin_earvn" $PERC ${LIM[@]+"${LIM[@]}"}
"$PY" scripts/evaluate.py --bench "$BENCH/awex_s20" --folds none --tiers 96 144 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/swin_awex" $PERC ${LIM[@]+"${LIM[@]}"}
for d in swin swin_earvn swin_awex; do echo "$RES/$d: $(ls "$RES/$d"/*.csv | wc -l | tr -d ' ') file"; done
echo "Done."
