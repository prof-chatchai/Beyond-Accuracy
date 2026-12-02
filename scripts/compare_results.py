"""Compare two results directories file by file.

IDENTICAL: same bytes after newline normalisation. NUMERIC: every number within the tolerance and all
text equal. DIFFERENT: anything else. MISSING: present in the reference only.
Usage: python scripts/compare_results.py <reference-dir> <new-dir> [--pattern "ktas*"] [--rtol 1e-6]
Exit status is 1 if any file is DIFFERENT or MISSING.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ATOL = 1e-9


def compare(a: Path, b: Path, rtol: float):
    x, y = (p.read_bytes().replace(b"\r\n", b"\n") for p in (a, b))
    if x == y:
        return "IDENTICAL", ""
    if a.suffix != ".csv":
        return "DIFFERENT", "text differs"
    p, q = pd.read_csv(a), pd.read_csv(b)
    if list(p.columns) != list(q.columns) or len(p) != len(q):
        return "DIFFERENT", f"shape {p.shape} vs {q.shape}"
    bad, worst = [], 0.0
    for c in p.columns:
        if p[c].dtype.kind in "if" and q[c].dtype.kind in "if":
            u, v = p[c].to_numpy(float), q[c].to_numpy(float)
            both_nan = np.isnan(u) & np.isnan(v)
            d = np.where(both_nan, 0.0, np.abs(u - v))
            d = np.where(np.isnan(d), np.inf, d)
            n = int((d > ATOL + rtol * np.abs(np.nan_to_num(u))).sum())
            worst = max(worst, float(d.max(initial=0)))
            if n:
                bad.append(f"{c}: {n}/{len(u)} cells, max {d.max():.3g}")
        else:
            n = int((p[c].astype(str) != q[c].astype(str)).sum())
            if n:
                bad.append(f"{c}: {n} text cells")
    return ("DIFFERENT", "; ".join(bad)) if bad else ("NUMERIC", f"max {worst:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--pattern", nargs="+", default=["**/*"])
    ap.add_argument("--rtol", type=float, default=1e-6)
    a = ap.parse_args()
    files = sorted({f for pat in a.pattern for f in a.reference.glob(pat) if f.is_file()})
    if not files:
        sys.exit("no reference files match")
    count = {}
    for f in files:
        rel = f.relative_to(a.reference)
        other = a.new / rel
        status, detail = compare(f, other, a.rtol) if other.exists() else ("MISSING", "")
        count[status] = count.get(status, 0) + 1
        print(f"{status:10s} {rel.as_posix()}  {detail}")
    print(count)
    sys.exit(1 if {"DIFFERENT", "MISSING"} & set(count) else 0)


if __name__ == "__main__":
    main()
