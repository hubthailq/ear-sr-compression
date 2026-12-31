#!/usr/bin/env bash
# Fill two empty cells of the per-size table on AMI. Scoring only, no training.
#   1. 48 px input (ground truth 192): JPEG 93, 85, 60 (level 75 and clean images already exist), so that the sign change point can be computed.
#   2. Measured degradation (est) at all three sizes 24, 36, 48 px, for the column Measured.
# Every model with published weights, as in scripts/run_wild_t2.sh; appends to results/t2 (existing files are skipped).
# Usage (from the repository root):  bash scripts/run_ami48.sh
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench); LIMIT (first N images, quick try);
#                        PERCEPTUAL=0 to run without LPIPS and DISTS.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"
P="configs/degrade_estimated.json"
[ -f "$P" ] || { echo "ERROR: $P is missing" >&2; exit 1; }
[ -d "$BENCH/ami/hr192" ] || { echo "ERROR: $BENCH/ami/hr192 is missing" >&2; exit 1; }
PERC="--require-perceptual"; [ "${PERCEPTUAL:-1}" = "0" ] && PERC="--no-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")

"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 192 --kinds bicjpeg93 bicjpeg85 bicjpeg60 \
      --out "$RES/t2" $PERC ${LIM[@]+"${LIM[@]}"}
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 96 144 192 --kinds est --degrade-params "$P" \
      --out "$RES/t2" $PERC ${LIM[@]+"${LIM[@]}"}
"$PY" scripts/summarize_t2.py --in "$RES/t2" --out "$RES/t2_summary"
echo "$RES/t2: $(ls "$RES"/t2/*__hr192_x4_bicjpeg{93,85,60}.csv "$RES"/t2/*_x4_est.csv 2>/dev/null | wc -l | tr -d ' ') new files"
echo "Done."
