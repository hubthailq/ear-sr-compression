#!/usr/bin/env bash
# Additional baseline: fine-tune a large network (RRDB, 16.7 million parameters, published PSNR-oriented weights)
# with EXACTLY the recipe of the SPAN est arm: measured degradation, 30% EarVN1.0 train-group images, brightness augmentation, 20,000 steps,
# batch 64, learning rate 2e-4, seed equal to the fold number. Question: when a large network also learns compression, how much does it beat SPAN.
# The only difference from SPAN: --amp (mixed precision), because RRDB at batch 64 needs about 12 GB in FP32, more than an RTX 3080.
# Set AMP=0 if the machine has enough memory. Run ids carry the prefix REV_ to keep them apart from the N2 block of the paper.
# Required order: folds 2, 3, 4 first. The recipe is fixed before the run; if the bright-image test reports UNSTABLE or
# training diverges, changes may be made on these three folds only. Folds 1 and 5 are run exactly once, at the end, with FINAL_RUN=1.
# Usage (from the repository root):  bash scripts/make_rrdb_jobs.sh                                   # folds 2 3 4 -> jobs/rrdb.txt
#                                    FINAL_RUN=1 FOLDS="1 5" bash scripts/make_rrdb_jobs.sh jobs/rrdb_final.txt
#                                    nohup python scripts/run_queue.py jobs/rrdb.txt > rrdb.log 2>&1 &
set -euo pipefail
OUT="${1:-jobs/rrdb.txt}"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
P="configs/degrade_estimated.json"
[ -f "$P" ] || { echo "ERROR: $P is missing" >&2; exit 1; }
A=(--ami-raw data/raw/AMI --bench data/bench/ami --degrade-params "$P")
X="--extra-dir data/raw/EarVN1.0 --extra-roles splits/earvn_roles.json --extra-name earvn --extra-prob 0.3"
FOLDS="${FOLDS:-2 3 4}"
FLAG=" --amp"; [ "${AMP:-1}" = "0" ] && FLAG=""
mkdir -p "$(dirname "$OUT")"
SEL="$("$PY" scripts/make_jobs.py n2 "${A[@]}" --baselines rrdb --extra="$X" | grep -- "--degrade est ")"
[ "$(printf '%s\n' "$SEL" | grep -c .)" = "1" ] || { echo "ERROR: make_jobs.py n2 did not produce exactly one est command for backbone rrdb" >&2; exit 1; }
: > "$OUT"
NF=0
for f in $FOLDS; do
  case "$f" in
    2|3|4) ;;
    1|5) [ "${FINAL_RUN:-0}" = "1" ] || { echo "ERROR: fold $f is run only at the end, once, with FINAL_RUN=1" >&2; exit 1; } ;;
    *) echo "ERROR: fold $f does not exist" >&2; exit 1;;
  esac
  printf '%s%s\n' "$SEL" "$FLAG" | sed -e "s/--exp N2 /--exp REV /" -e "s/--fold 2 /--fold $f /" >> "$OUT"
  NF=$((NF + 1))
done
N=$(grep -c . "$OUT")
[ "$N" = "$NF" ] || { echo "ERROR: expected $NF commands, got $N" >&2; exit 1; }
grep -q -- "--exp REV --backbone rrdb " "$OUT" || { echo "ERROR: the command does not carry --exp REV --backbone rrdb" >&2; exit 1; }
echo "written $OUT ($N commands; backbone: rrdb; folds: $FOLDS; amp:${FLAG:- off})"
