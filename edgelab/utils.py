"""Small helpers shared by every lab: fast mode, results folders, tables and figures."""
from __future__ import annotations

import os
import pathlib
import time

import numpy as np

# EDGELAB_FAST=1 makes every lab run in seconds (fewer epochs, less data).
# The tests and CI use it; in class, leave it off.
FAST = os.environ.get("EDGELAB_FAST", "0") == "1"


def epochs(normal: int, fast: int = 2) -> int:
    """Number of training epochs: `normal` in class, `fast` in fast mode."""
    return fast if FAST else normal


def results_dir(lab_file: str) -> pathlib.Path:
    """Folder next to the lab script where its outputs go (ignored by git)."""
    d = pathlib.Path(lab_file).resolve().parent / "results"
    d.mkdir(exist_ok=True)
    return d


def save_fig(fig, path) -> None:
    """Save a matplotlib figure and say where it went."""
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"  figure saved: {path}")


def table(rows, headers) -> str:
    """Return a plain-text table; also handy for pasting into a lab report."""
    cells = [[str(h) for h in headers]] + [[_fmt(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = []
    for k, r in enumerate(cells):
        lines.append("  ".join(c.rjust(w) for c, w in zip(r, widths)))
        if k == 0:
            lines.append("  ".join("-" * w for w in widths))
    out = "\n".join(lines)
    print(out)
    return out


def _fmt(c) -> str:
    if isinstance(c, (float, np.floating)):
        if c != 0 and (abs(c) < 1e-3 or abs(c) >= 1e5):
            return f"{c:.3e}"
        return f"{c:.4f}"
    return str(c)


def timeit(fn, *args, repeats: int = 50, warmup: int = 5):
    """Median time of fn(*args) in milliseconds, after warm-up runs."""
    for _ in range(warmup):
        fn(*args)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def header(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)
