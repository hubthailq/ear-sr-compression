#!/usr/bin/env bash
# Additional baselines:
#   1.  Restore then upscale: FBCNN (blind mode) then bicubic, and FBCNN then published SPAN   fbcnn_bicubic, fbcnn_span_ch48
#   2a. RRDB trained with real-world degradation, fidelity-oriented versions                    bsrnet, realesrnet
#   2b. RRDB fine-tuned with the recipe of the SPAN est arm (if runs/REV_* exist)               scripts/make_rrdb_jobs.sh
# Scoring only, no training. One configuration per baseline; report what comes out, do not rerun with another configuration.
# Scored together with the baselines already in the paper (bicubic, published SPAN, published RRDB, SPAN est arm) for paired comparison on the same images:
#   AMI      : three sizes; clean input, JPEG 93, 85, 75, estimated degradation            -> results/rev
#   EarVN1.0 : test group, size 96; clean input, JPEG 93, 75, estimated degradation        -> results/rev_earvn
#   AWEx     : sizes 96 and 144, the same four input kinds                                 -> results/rev_awex
#   Identification on real small images of EarVN1.0 and AWEx, three recognisers            -> results/recog/rev_*
#   Latency on this machine (GPU), 48×68 input                                             -> results/latency_review.csv
# Existing files are skipped, so it is safe to call again after more REV_* runs (folds 1, 5) are added.
# Usage (from the repository root):  bash scripts/get_weights.sh          # also downloads BSRNet, Real-ESRNet, FBCNN (first time)
#                                    nohup bash scripts/run_review.sh > review.log 2>&1 &
# Environment variables: PYTHON; RES (default results); BENCH (default data/bench); RUNS (default runs);
#                        LIMIT (score the first N images only, quick try); PERCEPTUAL=0 to run without LPIPS and DISTS;
#                        RECOG=0 skips identification; LATENCY=0 skips latency.
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results}"; BENCH="${BENCH:-data/bench}"; RUNS="${RUNS:-runs}"
P="configs/degrade_estimated.json"
PERC="--require-perceptual"; [ "${PERCEPTUAL:-1}" = "0" ] && PERC="--no-perceptual"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
for w in BSRNet.pth RealESRNet_x4plus.pth fbcnn_color.pth; do
  [ -f "${EARSR_WEIGHTS:-weights}/$w" ] || { echo "ERROR: weight file $w is missing; run: bash scripts/get_weights.sh" >&2; exit 1; }
done
shopt -s nullglob
OURS=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f*)
[ "${#OURS[@]}" -gt 0 ] || { echo "ERROR: no SPAN est-arm run found ($RUNS/N2_span-zero+xearvn_*_est_f*)" >&2; exit 1; }
REV=("$RUNS"/REV_*+*)
R=("${OURS[@]}" "${REV[@]}")
echo "existing: ${#OURS[@]} SPAN est-arm runs; new REV_* runs: ${#REV[@]}"
M=(--models bicubic span_ch48 rrdb_psnr bsrnet realesrnet fbcnn_bicubic fbcnn_span_ch48)

"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 96 144 192 --kinds bic bicjpeg93 bicjpeg85 bicjpeg75 est \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/rev" $PERC "${LIM[@]}"
"$PY" scripts/evaluate.py --bench "$BENCH/earvn" --folds none --tiers 96 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/rev_earvn" $PERC "${LIM[@]}"
"$PY" scripts/evaluate.py --bench "$BENCH/awex_s20" --folds none --tiers 96 144 --kinds bic bicjpeg93 bicjpeg75 est \
      --degrade-params "$P" "${M[@]}" --runs "${R[@]}" --out "$RES/rev_awex" $PERC "${LIM[@]}"
for d in rev rev_earvn rev_awex; do echo "$RES/$d: $(ls "$RES/$d"/*.csv | wc -l | tr -d ' ') file"; done

if [ "${RECOG:-1}" != "0" ]; then
  for tag in resnet18 resnet50 imagenet50; do
    case "$tag" in imagenet50) REC="imagenet-resnet50";; *) REC="$RUNS/RECOG_$tag/ckpt.pt";; esac
    "$PY" scripts/recog_eval.py --root data/raw/EarVN1.0 --roles splits/earvn_roles.json --recognizer "$REC" "${M[@]}" \
          --runs "${R[@]}" --out "$RES/recog/rev_$tag"
    "$PY" scripts/recog_eval.py --root data/raw/awex --recognizer "$REC" "${M[@]}" --runs "${R[@]}" --out "$RES/recog/rev_awex_$tag"
    for d in "rev_$tag" "rev_awex_$tag"; do
      "$PY" scripts/summarize_recog.py --in "$RES/recog/$d" --out "$RES/recog/${d}_summary" > /dev/null
    done
  done
fi

if [ "${LATENCY:-1}" != "0" ]; then
  "$PY" scripts/bench_local.py --models span_ch48 rrdb_psnr bsrnet fbcnn_bicubic fbcnn_span_ch48 --out "$RES/latency_review.csv"
fi

"$PY" scripts/summarize_review.py --results "$RES"
echo "Done. See: $RES/rev_summary/summary.md"
