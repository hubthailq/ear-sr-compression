#!/usr/bin/env python3
"""Mức JPEG của mọi ảnh tai nhỏ thật trong EarVN1.0 (cạnh ngắn 24-48 px), đọc từ bảng lượng tử của file.

Chỉ đọc phần đầu file, không giải mã ảnh; không dùng để huấn luyện hay chọn gì. Dùng cho mô tả phân bố mức nén
của cả bộ (nhóm 16 người "fit" chỉ dùng để khớp suy giảm huấn luyện).

  python scripts/jpeg_quality_survey.py --root data/raw/EarVN1.0 --out results/jpeg_quality_earvn.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earsr.data import wild  # noqa: E402
from earsr.degrade.fit_estimated import jpeg_quality_from_file  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw/EarVN1.0")
    ap.add_argument("--roles", default="splits/earvn_roles.json")
    ap.add_argument("--out", default="results/jpeg_quality_earvn.csv")
    ap.add_argument("--small", type=int, nargs=2, default=[24, 48])
    a = ap.parse_args(argv)
    files = sorted(p for p in Path(a.root).rglob("*") if p.suffix.lower() in wild.EXTS)
    roles, _ = wild.load_or_make_roles(sorted({p.parent.name for p in files}), a.roles)
    n = Counter()
    for p in files:
        with Image.open(p) as im:
            short = min(im.size)
        if a.small[0] <= short <= a.small[1]:
            q = jpeg_quality_from_file(p)
            n[(p.parent.name.split(".")[0], roles.get(p.parent.name, ""), -1 if q is None else q)] += 1
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "role", "jpeg_q", "images"])
        w.writerows([*k, v] for k, v in sorted(n.items()))
    print(f"{a.out}: {sum(n.values())} ảnh nhỏ của {len({k[0] for k in n})} người, từ {len(files)} ảnh")


if __name__ == "__main__":
    main()
