"""Check your own before/after agent runs.

Input CSV columns: use_case, task_id, version (before|after), and one numeric
metric column (default 'reward'; could be cost, latency, tool_calls).

  python -m agent_lift_check.check runs.csv --metric reward --lift 0.2

For each use case it reports the relative lift, a 95% interval from resampling
TASKS (paired when the same tasks ran on both versions), and how many runs
would be needed to confirm a lift of the given size.
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from .stats import Z_A, Z_B, rel_lift


def check(df: pd.DataFrame, metric: str = "reward", lift: float = 0.20,
          n_boot: int = 4000, seed: int = 0, min_tasks: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for uc, g in df.groupby("use_case"):
        t = g.pivot_table(index="task_id", columns="version", values=metric, aggfunc="mean")
        if "before" not in t or "after" not in t:
            continue
        paired = t.dropna()
        before_mean = g[g.version == "before"].groupby("task_id")[metric].mean()
        after_mean = g[g.version == "after"].groupby("task_id")[metric].mean()
        mb, ma = before_mean.mean(), after_mean.mean()
        if len(paired) >= min_tasks:
            mode = "paired"
            d = (paired["after"] - paired["before"]).to_numpy()
            boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
            sd_unit = d.std(ddof=1)
            n_tasks = len(d)
        else:
            mode = "unpaired"
            b, a = before_mean.to_numpy(), after_mean.to_numpy()
            n_tasks = min(len(a), len(b))
            boots = (a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
                     - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1))
            sd_unit = math.sqrt(np.var(a, ddof=1) + np.var(b, ddof=1)) if n_tasks > 1 else float("nan")
        lo, hi = np.percentile(boots, [2.5, 97.5])
        enough = n_tasks >= min_tasks
        target = abs(lift * mb) if mb else float("nan")
        need = math.ceil((Z_A + Z_B) ** 2 * sd_unit ** 2 / target ** 2) if target and sd_unit == sd_unit and target > 0 and sd_unit > 0 else None
        if not enough:
            verdict = "too few tasks"
        elif lo > 0 or hi < 0:
            verdict = "real change"
        else:
            verdict = "within noise"
        rows.append({
            "use_case": uc, "mode": mode, "tasks": n_tasks,
            "before": mb, "after": ma, "rel_lift": rel_lift(mb, ma),
            "ci_lo": lo if enough else float("nan"), "ci_hi": hi if enough else float("nan"),
            "verdict": verdict, f"tasks_needed_for_{int(lift*100)}pct": need,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--metric", default="reward")
    ap.add_argument("--lift", type=float, default=0.20)
    a = ap.parse_args()
    out = check(pd.read_csv(a.csv), a.metric, a.lift)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
