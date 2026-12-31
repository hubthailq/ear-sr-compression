#!/usr/bin/env bash
# FINAL RUN: train on the two held-out folds, 1 and 5.
# This is the first and only time these two folds are used. The list of arms is fixed before the run and is
# identical to that of folds 2, 3, 4 (nothing added or removed, no hyperparameter changed):
#   SPAN and DISP × (bic, generic, bicjpeg75, est), with EarVN1.0 train-group images    8 runs per fold
#   SPAN and DISP, bic, AMI only (label +pa)                                            2 runs per fold
#   SPAN × (jpegmix, jpegu)                                                             2 runs per fold
# 24 runs in total, about 12 hours on one RTX 3080. Afterwards: score_n2.sh, then run_recog.sh.
# NOT allowed: looking at the results and rerunning with another configuration, or dropping an arm from the paper because of its result.
# Usage (from the repository root):  bash scripts/make_final_jobs.sh [jobs/final.txt]
#                                    nohup python scripts/run_queue.py jobs/final.txt > final.log 2>&1 &
set -euo pipefail
OUT="${1:-jobs/final.txt}"
A="$(mktemp)"; B="$(mktemp)"
FINAL_RUN=1 FOLDS="1 5" bash scripts/make_n2b_jobs.sh "$A" > /dev/null
FINAL_RUN=1 FOLDS="1 5" BACKBONES="span" bash scripts/make_n2c_jobs.sh "$B" > /dev/null
mkdir -p "$(dirname "$OUT")"
cat "$A" "$B" > "$OUT"; rm -f "$A" "$B"
N=$(grep -c . "$OUT")
[ "$N" = "24" ] || { echo "ERROR: expected 24 commands, got $N" >&2; exit 1; }
[ "$(grep -c -- '--fold 1 ' "$OUT")" = "12" ] && [ "$(grep -c -- '--fold 5 ' "$OUT")" = "12" ] || { echo "ERROR: the number of commands per fold is not 12" >&2; exit 1; }
if grep -q -- '--fold [234] ' "$OUT"; then echo "ERROR: the list contains a development fold" >&2; exit 1; fi
echo "written $OUT ($N commands; held-out folds: 1 5; commit $(git rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "Final run: do not change the configuration and do not rerun based on the results."
