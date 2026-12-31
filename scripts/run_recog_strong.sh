#!/usr/bin/env bash
# A stronger recogniser: the DINOv2 ViT-B/14 backbone (pre-trained on LVD-142M, public weights through timm) in place of
# ResNet-18, with the same data, the same cosine margin loss and the same two protocols as the paper:
#   1. trained on large images of the training subjects only      -> runs/RECOG_dinov2_vitb14,        results/recog_strong/large_*
#   2. main protocol: one recogniser per upscaling method, also trained on real small images of the training subjects upscaled by that method
#                                                                  -> runs/RECOG_dinov2_vitb14_up-<m>, results/recog_strong/up_*
# Each scores the seven upscaling methods of the identification table on EarVN1.0 (test, viewer) and AWEx.
# Recipe fixed before the run, without search: as ResNet-18 (30 epochs, batch 64, AdamW, OneCycle, lr 3e-4, seed 0) except that
# the backbone learns with lr times 0.1 (fine-tuning a pre-trained backbone). Report what comes out.
# Criterion of "stronger", set in advance: rank-1 of LARGE probes (ref_large) above that of ResNet-18 under the same protocol.
# Needs: pip install timm (the first run downloads about 350 MB of DINOv2 weights from Hugging Face).
# Usage (from the repository root):  nohup bash scripts/run_recog_strong.sh > recog_strong.log 2>&1 &
# Environment variables: PYTHON; RES (default results/recog_strong); RUNS (default runs); ARCH (default dinov2_vitb14);
#                        METHODS (default seven methods); LIMIT (N images per subject, quick try).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog_strong}"; RUNS="${RUNS:-runs}"; ARCH="${ARCH:-dinov2_vitb14}"
"$PY" -c "import timm" 2>/dev/null || { echo "ERROR: timm is missing (pip install timm)" >&2; exit 1; }
EARVN=(--root data/raw/EarVN1.0 --roles splits/earvn_roles.json)
AWEX=(--root data/raw/awex)
TR=(--arch "$ARCH" --backbone-lr-mult 0.1)
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
read -r -a MS <<< "${METHODS:-bicubic span_ch48 est rrdb_est bsrnet realesrnet fbcnn_span_ch48}"
shopt -s nullglob
EST=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f?)
RRDB=("$RUNS"/REV_rrdb-zero+xearvn_pub_rand_x4_hrall_est_f?)
for m in "${MS[@]}"; do
  case "$m" in
    est) [ "${#EST[@]}" -eq 5 ] || { echo "ERROR: 5 SPAN est runs needed, found ${#EST[@]}" >&2; exit 1; };;
    rrdb_est) [ "${#RRDB[@]}" -eq 5 ] || { echo "ERROR: 5 RRDB est runs needed, found ${#RRDB[@]}" >&2; exit 1; };;
  esac
done
mkdir -p "$RES"
src_eval() {   # set SRC (upscaling used in training) and EV (upscaling used in scoring) for method $1
  case "$1" in
    est) SRC=(--sr-run "${EST[@]}"); EV=(--models --runs "${EST[@]}");;
    rrdb_est) SRC=(--sr-run "${RRDB[@]}"); EV=(--models --runs "${RRDB[@]}");;
    *) SRC=(--sr-model "$1"); EV=(--models "$1");;
  esac
}
score() {      # score method $1 with checkpoint $2, writing to $RES/<protocol $3>_{earvn,awex}_$1
  src_eval "$1"
  [ -f "$RES/$3_earvn_$1/meta.json" ] || "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$2" "${EV[@]}" \
        --out "$RES/$3_earvn_$1" ${LIM[@]+"${LIM[@]}"}
  [ -f "$RES/$3_awex_$1/meta.json" ] || "$PY" scripts/recog_eval.py "${AWEX[@]}" --recognizer "$2" "${EV[@]}" \
        --out "$RES/$3_awex_$1" ${LIM[@]+"${LIM[@]}"}
}
# 1. large images only
CK="$RUNS/RECOG_$ARCH"
echo "== [1/2] $ARCH, trained on large images only"
[ -f "$CK/ckpt.pt" ] || "$PY" scripts/train_recognizer.py "${EARVN[@]}" "${TR[@]}" --out "$CK" ${LIM[@]+"${LIM[@]}"}
cp "$CK/train_log.json" "$RES/train_log_large.json"
for m in "${MS[@]}"; do score "$m" "$CK/ckpt.pt" large; done
# 2. main protocol
for m in "${MS[@]}"; do
  echo "== [2/2] $ARCH, main protocol, $m"
  src_eval "$m"
  CK="$RUNS/RECOG_${ARCH}_up-$m"
  [ -f "$CK/ckpt.pt" ] || "$PY" scripts/train_recognizer.py "${EARVN[@]}" "${TR[@]}" "${SRC[@]}" --out "$CK" \
        ${LIM[@]+"${LIM[@]}"}
  cp "$CK/train_log.json" "$RES/train_log_up_$m.json"
  score "$m" "$CK/ckpt.pt" up
done
echo "$RES: $(ls -d "$RES"/*_earvn_* "$RES"/*_awex_* | wc -l | tr -d ' ') folders (expected $((4 * ${#MS[@]})))"
echo "Done."
