#!/usr/bin/env bash
# Check that the stage 1 finding generalises beyond AMI (scoring only, no training):
#   1. EarVN1.0 (test group) and AWEx: every model with published weights, inputs bicubic, JPEG 75, JPEG 93 and
#      the estimated degradation. Ground truth is a large image downscaled at least 2 times, so only size 96 exists (AWEx also size 144).
#   2. AMI: sweep of JPEG levels (60, 85, 93; level 75 already from run_stage1.sh) at sizes 96 and 144, to see from which level
#      models start to fall below bicubic. The real small images of EarVN1.0 are 52% at level 75 and 44% at level 93.
# Usage (from the repository root):  bash scripts/run_wild_t2.sh
# Environment variables: PYTHON; RES (result folder, default results); BENCH (default data/bench);
#                        LIMIT (score the first N images only, quick try); PERCEPTUAL=0 to run without LPIPS and DISTS.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"
P="configs/degrade_estimated.json"
[ -f "$P" ] || { echo "ERROR: $P is missing (run scripts/fit_degradation.py first)" >&2; exit 1; }
[ -f splits/earvn_roles.json ] || { echo "ERROR: splits/earvn_roles.json is missing" >&2; exit 1; }
PERC="--require-perceptual"; [ "${PERCEPTUAL:-1}" = "0" ] && PERC="--no-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
KINDS=(bic bicjpeg75 bicjpeg93 est)

# 1a. EarVN1.0, test group (these subjects are never used to train or to fit parameters)
"$PY" scripts/build_wild.py --root data/raw/EarVN1.0 --name earvn --out "$BENCH/earvn" --tiers 96 \
      --roles splits/earvn_roles.json --role test
"$PY" scripts/evaluate.py --bench "$BENCH/earvn" --folds none --tiers 96 --kinds "${KINDS[@]}" \
      --degrade-params "$P" --out "$RES/t2_earvn" $PERC "${LIM[@]}"
"$PY" scripts/summarize_t2.py --in "$RES/t2_earvn" --out "$RES/t2_earvn_summary"

# 1b. AWEx (never used for training), safety margin 2
"$PY" scripts/build_wild.py --root data/raw/awex --name awex --out "$BENCH/awex_s20" --tiers 96 144 --safety 2.0
"$PY" scripts/evaluate.py --bench "$BENCH/awex_s20" --folds none --tiers 96 144 --kinds "${KINDS[@]}" \
      --degrade-params "$P" --out "$RES/t2_awex" $PERC "${LIM[@]}"
"$PY" scripts/summarize_t2.py --in "$RES/t2_awex" --out "$RES/t2_awex_summary"

# 2. AMI: sweep of JPEG levels (appends to results/t2; existing files are skipped)
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 96 144 --kinds bicjpeg60 bicjpeg85 bicjpeg93 \
      --out "$RES/t2" $PERC "${LIM[@]}"
"$PY" scripts/summarize_t2.py --in "$RES/t2" --out "$RES/t2_summary"
echo "Done. See: $RES/t2_earvn_summary/T2_summary.md, $RES/t2_awex_summary/T2_summary.md, $RES/t2_summary/T2_summary.md"
