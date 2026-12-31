#!/usr/bin/env bash
# Generate the commands of the repeated block n2, after models fine-tuned on AMI alone were found to
# fail on images with bright regions. Ten training runs per fold, all with brightness augmentation (the train.py default):
#   8 runs: 2 backbones × 4 degradation types (bic, generic, est, bicjpeg75), adding EarVN1.0 train-group images (30% of samples);
#   2 runs: AMI only, bic degradation, both backbones (label +pa), to separate the effect of the extra images from that of augmentation.
# Usage (from the repository root):  bash scripts/make_n2b_jobs.sh [jobs/n2b.txt]                      # fold 2
#                                    FOLDS="3 4" bash scripts/make_n2b_jobs.sh jobs/n2b_f34.txt        # the other two development folds
#                                    nohup python scripts/run_queue.py jobs/n2b.txt > n2b.log 2>&1 &
# FOLDS may contain 2, 3, 4 only. Folds 1 and 5 are held out until the final run and are opened only through scripts/make_final_jobs.sh. The seed of a run equals the fold number.
set -euo pipefail
OUT="${1:-jobs/n2b.txt}"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
A=(--ami-raw data/raw/AMI --bench data/bench/ami --degrade-params configs/degrade_estimated.json)
X="--extra-dir data/raw/EarVN1.0 --extra-roles splits/earvn_roles.json --extra-name earvn --extra-prob 0.3"
mkdir -p "$(dirname "$OUT")"
FOLDS="${FOLDS:-2}"
TMP="$(mktemp)"
"$PY" scripts/make_jobs.py n2 "${A[@]}" --extra="$X" > "$TMP"
grep -- "--degrade generic" "$TMP" | sed 's/--degrade generic/--degrade bicjpeg75/' >> "$TMP"
"$PY" scripts/make_jobs.py n2 "${A[@]}" --extra="--tag pa" | grep -- "--degrade bic " >> "$TMP"
[ "$(grep -c -- "--fold 2 " "$TMP")" = "10" ] || { echo "ERROR: expected 10 fold-2 commands from make_jobs.py" >&2; exit 1; }
: > "$OUT"
NF=0
for f in $FOLDS; do
  case "$f" in
    2|3|4) ;;
    1|5) [ "${FINAL_RUN:-0}" = "1" ] || { echo "ERROR: fold $f is held out; only scripts/make_final_jobs.sh may open it" >&2; exit 1; } ;;
    *) echo "ERROR: fold $f does not exist" >&2; exit 1;;
  esac
  sed "s/--fold 2 /--fold $f /" "$TMP" >> "$OUT"
  NF=$((NF + 1))
done
rm -f "$TMP"
N=$(grep -c . "$OUT")
[ "$N" = "$((10 * NF))" ] || { echo "ERROR: expected $((10 * NF)) commands, got $N" >&2; exit 1; }
echo "written $OUT ($N commands, folds: $FOLDS)"
