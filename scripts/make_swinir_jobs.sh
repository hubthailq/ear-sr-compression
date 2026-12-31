#!/usr/bin/env bash
# Fine-tune a transformer model (SwinIR-light, 0.93 million parameters, published ×4 weights) with EXACTLY the recipe of the SPAN
# est arm: measured degradation, 30% EarVN1.0 train-group images, brightness
# augmentation, 20,000 steps, batch 64, learning rate 2e-4, seed equal to the fold number. A bicubic arm on the same folds is added for a like-for-like comparison.
# Question: with a transformer, does the training degradation still matter more than the architecture, as with SPAN and RRDB.
# Default folds 2 and 3 (development folds; folds 1 and 5 are held out and not used here).
# --amp is on as for RRDB so that it fits in the memory of an RTX 3080; set AMP=0 if memory allows. Run ids carry the prefix SWIN_.
# The recipe is fixed before the run, without search; if the bright-image test reports UNSTABLE, record it and do not tune to make it look better.
# Usage (from the repository root):  bash scripts/make_swinir_jobs.sh                       # -> jobs/swinir.txt (4 commands)
#                                    nohup python scripts/run_queue.py jobs/swinir.txt > swinir.log 2>&1 &
# Environment variables: FOLDS (default "2 3"); KINDS (default "est bic"); AMP; PYTHON.
set -euo pipefail
OUT="${1:-jobs/swinir.txt}"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
P="configs/degrade_estimated.json"
[ -f "$P" ] || { echo "ERROR: $P is missing" >&2; exit 1; }
A=(--ami-raw data/raw/AMI --bench data/bench/ami --degrade-params "$P")
X="--extra-dir data/raw/EarVN1.0 --extra-roles splits/earvn_roles.json --extra-name earvn --extra-prob 0.3"
FOLDS="${FOLDS:-2 3}"; KINDS="${KINDS:-est bic}"
FLAG=" --amp"; [ "${AMP:-1}" = "0" ] && FLAG=""
mkdir -p "$(dirname "$OUT")"
ALL="$("$PY" scripts/make_jobs.py n2 "${A[@]}" --baselines swinir --extra="$X")"
: > "$OUT"
NE=0
for k in $KINDS; do
  SEL="$(printf '%s\n' "$ALL" | grep -- "--backbone swinir " | grep -- "--degrade $k " || true)"
  [ "$(printf '%s\n' "$SEL" | grep -c .)" = "1" ] || { echo "ERROR: make_jobs.py did not produce exactly one $k command for swinir" >&2; exit 1; }
  for f in $FOLDS; do
    case "$f" in 2|3|4) ;; *) echo "ERROR: development folds 2, 3, 4 only (fold $f is held out)" >&2; exit 1;; esac
    printf '%s%s\n' "$SEL" "$FLAG" | sed -e "s/--exp N2 /--exp SWIN /" -e "s/--fold 2 /--fold $f /" >> "$OUT"
    NE=$((NE + 1))
  done
done
N=$(grep -c . "$OUT")
[ "$N" = "$NE" ] || { echo "ERROR: expected $NE commands, got $N" >&2; exit 1; }
grep -q -- "--exp SWIN --backbone swinir " "$OUT" || { echo "ERROR: the command does not carry --exp SWIN --backbone swinir_light" >&2; exit 1; }
echo "written $OUT ($N commands; kinds: $KINDS; folds: $FOLDS; amp:${FLAG:- off})"
