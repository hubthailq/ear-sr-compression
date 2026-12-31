#!/usr/bin/env bash
# Codecs other than JPEG. Scoring only, no training.
# Question fixed before the run: with WebP and AVIF, do published models add a residual to the compression error (b > 1) and change sign
# against bicubic as with JPEG; if so, at which ratio E_c/E_i (compared with JPEG on the same images, AMI 36 px).
# Quality levels chosen on 100 AMI images so that E_c/E_i of bicubic covers the same range as JPEG 93 to 60:
#   WebP 95, 90, 85, 75, 60 (about 0.11 / 0.26 / 0.43 / 0.89 / 1.18); AVIF 90, 85, 80, 70, 60 (0.10 / 0.18 / 0.30 / 0.51 / 0.79).
# AMI 36 px (ground truth 144), every model with published weights; clean images taken from results/t2.
# Usage (from the repository root):  bash scripts/run_codec.sh
# Environment variables: PYTHON; RES (default results/codec); BENCH (default data/bench); LIMIT (first N images, quick try).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/codec}"; BENCH="${BENCH:-data/bench}"
LIM=(); [ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
"$PY" - <<'EOF'
import cv2, numpy as np
x = np.full((24, 36, 3), 128, np.uint8)
for ext, f in ((".webp", cv2.IMWRITE_WEBP_QUALITY), (".avif", cv2.IMWRITE_AVIF_QUALITY)):
    ok, _ = cv2.imencode(ext, x, [f, 50])
    assert ok, f"OpenCV {cv2.__version__} cannot encode {ext}"
print("OpenCV", cv2.__version__, "can encode WebP and AVIF")
EOF
KINDS=(bicwebp95 bicwebp90 bicwebp85 bicwebp75 bicwebp60 bicavif90 bicavif85 bicavif80 bicavif70 bicavif60)
"$PY" scripts/evaluate.py --bench "$BENCH/ami" --tiers 144 --kinds "${KINDS[@]}" --out "$RES" --no-perceptual \
      ${LIM[@]+"${LIM[@]}"}
echo "$RES: $(ls "$RES"/*.csv | wc -l | tr -d ' ') file"
echo "Done."
