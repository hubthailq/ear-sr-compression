#!/usr/bin/env bash
# Block n2c: separate the "there is compression" part from the "measured from data" part of the estimated degradation.
# Two new training arms, with the same recipe as the repeated block n2 (30% EarVN1.0 train-group images,
# brightness augmentation), differing only in the degradation:
#   jpegmix : bicubic then JPEG with the measured distribution of levels (configs/degrade_estimated.json); no blur, no noise;
#   jpegu   : bicubic then JPEG with levels drawn uniformly from 60 to 95; nothing measured from data.
# Reading the result: est above jpegmix -> blur and noise contribute; est level with jpegmix -> the gain is only the level distribution;
#                     jpegu level with jpegmix -> the distribution need not be measured.
# Usage (from the repository root):  bash scripts/make_n2c_jobs.sh [jobs/n2c.txt]             # SPAN, folds 2 3 4: 6 commands
#                                    BACKBONES="span disp26" bash scripts/make_n2c_jobs.sh    # add the second backbone: 12 commands
#                                    nohup python scripts/run_queue.py jobs/n2c.txt > n2c.log 2>&1 &
# FOLDS may contain 2, 3, 4 only. Folds 1 and 5 are held out until the final run and are opened only through scripts/make_final_jobs.sh. The seed of a run equals the fold number.
set -euo pipefail
OUT="${1:-jobs/n2c.txt}"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
P="configs/degrade_estimated.json"
[ -f "$P" ] || { echo "ERROR: $P is missing" >&2; exit 1; }
A=(--ami-raw data/raw/AMI --bench data/bench/ami --degrade-params "$P")
X="--extra-dir data/raw/EarVN1.0 --extra-roles splits/earvn_roles.json --extra-name earvn --extra-prob 0.3"
FOLDS="${FOLDS:-2 3 4}"; BACKBONES="${BACKBONES:-span}"
mkdir -p "$(dirname "$OUT")"
TMP="$(mktemp)"; SEL="$(mktemp)"
"$PY" scripts/make_jobs.py n2 "${A[@]}" --extra="$X" | grep -- "--degrade generic " > "$TMP"
NB=0
for b in $BACKBONES; do
  grep -- "--backbone $b " "$TMP" >> "$SEL" || { echo "ERROR: make_jobs.py n2 produced no command for backbone $b" >&2; exit 1; }
  NB=$((NB + 1))
done
: > "$OUT"
NF=0
for f in $FOLDS; do
  case "$f" in
    2|3|4) ;;
    1|5) [ "${FINAL_RUN:-0}" = "1" ] || { echo "ERROR: fold $f is held out; only scripts/make_final_jobs.sh may open it" >&2; exit 1; } ;;
    *) echo "ERROR: fold $f does not exist" >&2; exit 1;;
  esac
  sed -e "s/--fold 2 /--fold $f /" -e "s#--degrade generic #--degrade jpegmix --degrade-params $P #" "$SEL" >> "$OUT"
  sed -e "s/--fold 2 /--fold $f /" -e "s/--degrade generic /--degrade jpegu /" "$SEL" >> "$OUT"
  NF=$((NF + 1))
done
rm -f "$TMP" "$SEL"
N=$(grep -c . "$OUT")
[ "$N" = "$((2 * NB * NF))" ] || { echo "ERROR: expected $((2 * NB * NF)) commands, got $N" >&2; exit 1; }
echo "written $OUT ($N commands; backbones: $BACKBONES; folds: $FOLDS)"
