#!/usr/bin/env bash
# Ear identification on real small images.
#   1. Train two recognisers (ResNet-18 and ResNet-50), only on large images of EarVN1.0 subjects with role train, fit, clf.
#   2. Score every upscaling method on the real small images of two sets:
#        EarVN1.0, test and viewer groups (subjects not used to train SR or the recognisers);
#        AWEx, all subjects (this set was never used to train anything);
#      each set with three recognisers: ResNet-18, ResNet-50, and a frozen ImageNet network that has never seen ear images.
#   3. Summarise: results/recog/<name>_summary/summary.md (with a table split by the JPEG level of the probe file, for JPEG probes).
# Existing files are skipped, so it is safe to call again after more runs are added.
# Usage (from the repository root):  bash scripts/run_recog.sh
# Environment variables: PYTHON; RES (default results/recog); RUNS (default runs).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog}"; RUNS="${RUNS:-runs}"
EARVN=(--root data/raw/EarVN1.0 --roles splits/earvn_roles.json)
AWEX=(--root data/raw/awex)
shopt -s nullglob
R=("$RUNS"/N2_*+*)
[ "${#R[@]}" -gt 0 ] || { echo "ERROR: no run matches $RUNS/N2_*+*" >&2; exit 1; }
mkdir -p "$RES"
for arch in resnet18 resnet50; do
  [ -f "$RUNS/RECOG_$arch/ckpt.pt" ] || "$PY" scripts/train_recognizer.py "${EARVN[@]}" --arch "$arch" --out "$RUNS/RECOG_$arch"
done
cp "$RUNS/RECOG_resnet18/train_log.json" "$RES/recognizer_train_log.json"
cp "$RUNS/RECOG_resnet50/train_log.json" "$RES/recognizer_resnet50_train_log.json"
M=(--models bicubic span_ch48 disp26 rrdb_psnr bsrgan realesrgan)
for tag in resnet18 resnet50 imagenet50; do
  case "$tag" in imagenet50) REC="imagenet-resnet50";; *) REC="$RUNS/RECOG_$tag/ckpt.pt";; esac
  "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$REC" "${M[@]}" --runs "${R[@]}" --out "$RES/$tag"
  "$PY" scripts/recog_eval.py "${AWEX[@]}" --recognizer "$REC" "${M[@]}" --runs "${R[@]}" --out "$RES/awex_$tag"
  for d in "$tag" "awex_$tag"; do "$PY" scripts/summarize_recog.py --in "$RES/$d" --out "$RES/${d}_summary" > /dev/null; done
done
# images for the qualitative figure: 12 probes spread over many subjects, six methods (folder _qual is not committed to git)
Q=("$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_generic_f2 "$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_bicjpeg75_f2
   "$RUNS"/N2_span-zero+xearvn_pub_rand_x4_hrall_est_f2)
[ -d "$RES/sr2/bicubic" ] || "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$RUNS/RECOG_resnet18/ckpt.pt" \
      --models bicubic span_ch48 bsrgan --runs "${Q[@]}" --out "$RES/_qual" --save-sr "$RES/sr2" --save-n 12 > /dev/null
echo "Done. See: $RES/resnet18_summary/summary.md (EarVN1.0) and $RES/awex_resnet18_summary/summary.md (AWEx)"
