#!/usr/bin/env bash
# Variation due to the training seed.
# Question fixed before the run: on fold 1, three SPAN arms (bic, bicjpeg75, est) trained again with seeds 101 and 102,
# with all hyperparameters of the final run (default seed = fold number = 1). How much the PSNR of an arm varies over three seeds,
# and whether the differences between arms (est minus bicjpeg75, est minus bic) change sign. Nothing is chosen from this result.
# 6 training runs (about 3 hours on one RTX 3080), then all 9 runs of fold 1 are scored on AMI, EarVN1.0, AWEx.
# Usage (from the repository root):  nohup bash scripts/run_seeds.sh > seeds.log 2>&1 &
# Environment variables: PYTHON; RES (default results/seeds); BENCH (default data/bench); RUNS (default runs);
#                        ITERS (quick try only, default as in the final run); LIMIT (first N images when scoring, quick try).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/seeds}"; BENCH="${BENCH:-data/bench}"; RUNS="${RUNS:-runs}"
P="configs/degrade_estimated.json"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
JOBS=jobs/seeds.txt
mkdir -p jobs "$RES"
T="$(mktemp)"
FINAL_RUN=1 FOLDS="1" bash scripts/make_n2b_jobs.sh "$T" > /dev/null
: > "$JOBS"
for k in bic bicjpeg75 est; do
  line=$(grep -- "--backbone span " "$T" | grep -- "--degrade $k " | grep -v -- "--tag pa" || true)
  [ "$(printf '%s\n' "$line" | grep -c .)" = "1" ] || { echo "ERROR: did not find exactly one SPAN $k fold 1 command" >&2; exit 1; }
  for s in 101 102; do
    cmd="$line --seed $s"
    [ -n "${ITERS:-}" ] && cmd="$(printf '%s' "$cmd" | sed "s/--iters [0-9]*/--iters $ITERS/")"
    [ "$PY" != "python" ] && cmd="$(printf '%s' "$cmd" | sed "s/^python /$PY /")"
    echo "$cmd" >> "$JOBS"
  done
done
rm -f "$T"
[ "$(grep -c . "$JOBS")" = "6" ] || { echo "ERROR: 6 commands expected" >&2; exit 1; }
echo "written $JOBS (6 commands)"
"$PY" scripts/run_queue.py "$JOBS"

shopt -s nullglob
R=()
for k in bic bicjpeg75 est; do
  R+=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_${k}_f1 "$RUNS"/N2_span-zero+xearvn+s10[12]_pub_rand_x4_hrall_${k}_f1)
done
[ "${#R[@]}" = "9" ] || { echo "ERROR: 9 fold-1 runs needed, found ${#R[@]}" >&2; exit 1; }
for r in "${R[@]}"; do [ -f "$r/ckpt/best.pt" ] || { echo "ERROR: $r is not finished" >&2; exit 1; }; done
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 144 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" --models bicubic --runs "${R[@]}" --out "$RES/ami" --no-perceptual ${LIM[@]+"${LIM[@]}"}
"$PY" scripts/evaluate.py --bench "$BENCH/earvn" --folds none --tiers 96 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" --models bicubic --runs "${R[@]}" --out "$RES/earvn" --no-perceptual ${LIM[@]+"${LIM[@]}"}
"$PY" scripts/evaluate.py --bench "$BENCH/awex_s20" --folds none --tiers 96 144 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" --models bicubic --runs "${R[@]}" --out "$RES/awex" --no-perceptual ${LIM[@]+"${LIM[@]}"}
for d in ami earvn awex; do echo "$RES/$d: $(ls "$RES/$d"/*.csv | wc -l | tr -d ' ') file"; done
echo "Done."
