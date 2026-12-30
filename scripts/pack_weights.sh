#!/usr/bin/env bash
# Đóng gói trọng số đã huấn luyện của mọi lần chạy có kết quả trong results/, để lưu trữ cùng bài.
# Danh sách lần chạy lấy từ chính các file kết quả, không chọn tay:
#   - mô hình SR: tiền tố "<mã lần chạy>__" của file kết quả theo ảnh, và khóa "runs" trong meta.json;
#   - bộ nhận dạng: khóa "recognizer" trong meta.json của results/recog*.
# Mỗi lần chạy SR lấy config.json, ckpt/best.pt và stress.json (không lấy last.pt, chỉ để chạy tiếp);
# mỗi bộ nhận dạng lấy ckpt.pt và train_log.json. Thiếu file nào thì dừng và in tên.
# Dùng (từ gốc repo, trên máy có runs/):  bash scripts/pack_weights.sh [earsr_weights.tar.gz]
# Biến môi trường: RUNS (mặc định runs); RES (mặc định results); PYTHON;
#                  SKIP_DINOV2=1 bỏ các bộ nhận dạng DINOv2 (lớn; chỉ dùng ở phần bổ sung).
set -euo pipefail
OUT="${1:-earsr_weights.tar.gz}"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
RUNS="${RUNS:-runs}"; RES="${RES:-results}"
[ -e "$OUT" ] && { echo "LỖI: $OUT đã tồn tại" >&2; exit 1; }
[ -d "$RUNS" ] && [ -d "$RES" ] || { echo "LỖI: cần thư mục $RUNS và $RES (chạy từ gốc repo)" >&2; exit 1; }
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
"$PY" - "$RUNS" "$RES" "$STAGE/earsr_weights" "${SKIP_DINOV2:-0}" <<'EOF'
import csv, hashlib, json, re, shutil, sys
from pathlib import Path

runs, res, dst, skip_dino = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "1"
sr, rec = set(), set()
for f in res.rglob("*.csv"):
    if "__" in f.name:
        rid = f.name.split("__")[0]
        if re.match(r"^[A-Z0-9]+_", rid) and (runs / rid).is_dir():
            sr.add(rid)
for f in res.rglob("meta.json"):
    m = json.loads(f.read_text())
    for r in m.get("runs") or []:
        sr.add(Path(r).name)
    r = m.get("recognizer")
    if isinstance(r, str) and r.startswith("runs/"):
        rec.add(Path(r).parent.name)
if skip_dino:
    rec = {r for r in rec if "dinov2" not in r}
status = {}
if (res / "runs.csv").is_file():
    status = {r["run_id"]: r["status"] for r in csv.DictReader(open(res / "runs.csv"))}

want = []   # (mã lần chạy, loại, file tương đối trong thư mục lần chạy, bắt buộc)
for rid in sorted(sr):
    want += [(rid, "sr", "config.json", True), (rid, "sr", "ckpt/best.pt", True), (rid, "sr", "stress.json", False)]
for rid in sorted(rec):
    want += [(rid, "recogniser", "ckpt.pt", True), (rid, "recogniser", "train_log.json", False)]
missing = [f"{runs / rid / p}" for rid, _, p, req in want if req and not (runs / rid / p).is_file()]
if missing:
    print("LỖI: thiếu file:", *missing, sep="\n  ", file=sys.stderr)
    sys.exit(1)

rows, total = [], 0
for rid, kind, p, _ in want:
    src = runs / rid / p
    if not src.is_file():
        continue
    out = dst / "runs" / rid / p
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    n = out.stat().st_size
    total += n
    rows.append((f"runs/{rid}/{p}", kind, status.get(rid, "") if kind == "sr" else "", n, h))
with open(dst / "MANIFEST.tsv", "w") as fh:
    fh.write("path\tkind\trun_status\tbytes\tsha256\n")
    for r in rows:
        fh.write("\t".join(map(str, r)) + "\n")
(dst / "README.txt").write_text(
    "Trained weights for the paper 'Efficient Super-Resolution of Small Compressed Ear Images'.\n"
    "Unpack at the root of the code repository; runs/<run id>/ then matches the run ids in results/.\n"
    "SR models: config.json and ckpt/best.pt, loaded with --runs runs/<run id> in scripts/evaluate.py.\n"
    "Recognisers: runs/RECOG_*/ckpt.pt, loaded with --recognizer in scripts/recog_eval.py.\n"
    "MANIFEST.tsv lists every file with its size and SHA-256. Runs with run_status 'excluded' are the\n"
    "AMI-only fine-tuning runs reported as a failure case; they are kept so that this result can be checked.\n")
print(f"{len(sr)} lần chạy SR, {len(rec)} bộ nhận dạng, {len(rows)} file, {total / 1e6:.1f} MB trước khi nén")
EOF
tar -czf "$OUT" -C "$STAGE" earsr_weights
echo "đã ghi $OUT ($(du -h "$OUT" | cut -f1)); danh sách file và SHA-256 trong earsr_weights/MANIFEST.tsv"
