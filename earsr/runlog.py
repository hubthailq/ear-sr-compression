"""Log of runs: ``results/runs.csv``, one row per run.

Status: running | done | failed | excluded. An excluded run is not
deleted; the reason is in column ``reason``. Recording the same ``run_id`` again updates the row.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

BASE = ["run_id", "status", "reason", "started", "updated", "git_commit", "host"]
STATUSES = ("running", "done", "failed", "excluded")


def read(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def record(path: str | Path, run_id: str, status: str, reason: str = "", **fields) -> dict:
    """Add or update the row of ``run_id``. Returns the row as written."""
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = read(path)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    row = next((r for r in rows if r["run_id"] == run_id), None)
    if row is None:
        row = {"run_id": run_id, "started": now}
        rows.append(row)
    if status == "running":
        row["started"] = now
    row.update(status=status, reason=reason, updated=now, **{k: str(v) for k, v in fields.items()})
    row.setdefault("host", os.uname().nodename if hasattr(os, "uname") else "")
    cols = list(BASE)
    for r in rows:
        cols += [k for k in r if k not in cols]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return row


def status_of(path: str | Path, run_id: str) -> str | None:
    return next((r["status"] for r in read(path) if r["run_id"] == run_id), None)
