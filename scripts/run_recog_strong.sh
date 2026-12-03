#!/usr/bin/env bash
# Bộ nhận dạng mạnh hơn: mô hình nền DINOv2 ViT-B/14 (pretrain trên LVD-142M, trọng số công khai qua timm) thay cho
# ResNet-18, cùng dữ liệu, cùng hàm mất mát cosine có biên, cùng hai giao thức của bài:
#   1. chỉ học ảnh lớn của người học                         -> runs/RECOG_dinov2_vitb14,        results/recog_strong/large_*
#   2. giao thức chính: mỗi cách phóng một bộ nhận dạng, học thêm ảnh nhỏ thật của người học phóng bằng chính cách đó
#                                                             -> runs/RECOG_dinov2_vitb14_up-<m>, results/recog_strong/up_*
# Mỗi bộ chấm bảy cách phóng của Bảng 5 trên EarVN1.0 (test, viewer) và AWEx.
# Công thức cố định trước khi chạy, không dò: như ResNet-18 (30 epoch, batch 64, AdamW, OneCycle, lr 3e-4, seed 0) trừ
# backbone học với lr nhân 0,1 (tinh chỉnh mô hình nền đã pretrain). Ra số nào báo số đó.
# Tiêu chí "mạnh hơn" đặt trước: hạng 1 của ảnh dò LỚN (ref_large) cao hơn ResNet-18 cùng giao thức.
# Cần: pip install timm (lần đầu tải trọng số DINOv2 khoảng 350 MB từ Hugging Face).
# Dùng (từ gốc repo):  nohup bash scripts/run_recog_strong.sh > recog_strong.log 2>&1 &
# Biến môi trường: PYTHON; RES (mặc định results/recog_strong); RUNS (mặc định runs); ARCH (mặc định dinov2_vitb14);
#                  METHODS (mặc định bảy cách); LIMIT (N ảnh mỗi người, để thử).
set -euo pipefail
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RES="${RES:-results/recog_strong}"; RUNS="${RUNS:-runs}"; ARCH="${ARCH:-dinov2_vitb14}"
"$PY" -c "import timm" 2>/dev/null || { echo "LỖI: thiếu timm (pip install timm)" >&2; exit 1; }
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
    est) [ "${#EST[@]}" -eq 5 ] || { echo "LỖI: cần 5 lần chạy SPAN est, thấy ${#EST[@]}" >&2; exit 1; };;
    rrdb_est) [ "${#RRDB[@]}" -eq 5 ] || { echo "LỖI: cần 5 lần chạy RRDB est, thấy ${#RRDB[@]}" >&2; exit 1; };;
  esac
done
mkdir -p "$RES"
src_eval() {   # đặt SRC (cách phóng lúc học) và EV (cách phóng lúc chấm) cho phương pháp $1
  case "$1" in
    est) SRC=(--sr-run "${EST[@]}"); EV=(--models --runs "${EST[@]}");;
    rrdb_est) SRC=(--sr-run "${RRDB[@]}"); EV=(--models --runs "${RRDB[@]}");;
    *) SRC=(--sr-model "$1"); EV=(--models "$1");;
  esac
}
score() {      # chấm phương pháp $1 bằng checkpoint $2, ghi vào $RES/<giao thức $3>_{earvn,awex}_$1
  src_eval "$1"
  [ -f "$RES/$3_earvn_$1/meta.json" ] || "$PY" scripts/recog_eval.py "${EARVN[@]}" --recognizer "$2" "${EV[@]}" \
        --out "$RES/$3_earvn_$1" ${LIM[@]+"${LIM[@]}"}
  [ -f "$RES/$3_awex_$1/meta.json" ] || "$PY" scripts/recog_eval.py "${AWEX[@]}" --recognizer "$2" "${EV[@]}" \
        --out "$RES/$3_awex_$1" ${LIM[@]+"${LIM[@]}"}
}
# 1. chỉ ảnh lớn
CK="$RUNS/RECOG_$ARCH"
echo "== [1/2] $ARCH, chỉ học ảnh lớn"
[ -f "$CK/ckpt.pt" ] || "$PY" scripts/train_recognizer.py "${EARVN[@]}" "${TR[@]}" --out "$CK" ${LIM[@]+"${LIM[@]}"}
cp "$CK/train_log.json" "$RES/train_log_large.json"
for m in "${MS[@]}"; do score "$m" "$CK/ckpt.pt" large; done
# 2. giao thức chính
for m in "${MS[@]}"; do
  echo "== [2/2] $ARCH, giao thức chính, $m"
  src_eval "$m"
  CK="$RUNS/RECOG_${ARCH}_up-$m"
  [ -f "$CK/ckpt.pt" ] || "$PY" scripts/train_recognizer.py "${EARVN[@]}" "${TR[@]}" "${SRC[@]}" --out "$CK" \
        ${LIM[@]+"${LIM[@]}"}
  cp "$CK/train_log.json" "$RES/train_log_up_$m.json"
  score "$m" "$CK/ckpt.pt" up
done
echo "$RES: $(ls -d "$RES"/*_earvn_* "$RES"/*_awex_* | wc -l | tr -d ' ') thư mục (cần $((4 * ${#MS[@]})))"
echo "Xong."
