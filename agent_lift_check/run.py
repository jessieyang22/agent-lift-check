"""Run the full analysis: python -m agent_lift_check.run [--cache data/raw]"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from . import load, stats

A, B = "gpt-4o", "claude-3.5-sonnet-new"


def main(cache: str = "data/raw", out: str = "results") -> dict:
    os.makedirs(out, exist_ok=True)
    runs = load.load_runs(cache)
    runs.to_csv("data/runs.csv", index=False)

    flips = stats.flip_rate(runs)
    aa = stats.aa_lifts(runs)
    noise = stats.noise_summary(aa)
    ab = stats.clustered_ab(runs, A, B, "reward", trials=4)
    ab_cost = stats.clustered_ab(runs, A, B, "tool_calls", trials=4)
    ss = stats.sample_sizes(runs, B)

    uc = (runs.groupby(["domain", "use_case"])
              .agg(tasks=("task_id", "nunique"), runs=("reward", "size"))
              .reset_index().sort_values(["domain", "tasks"], ascending=[True, False]))

    for name, df in [("flip_rate", flips), ("aa_lifts", aa), ("noise_floor", noise),
                     ("ab_reward", ab), ("ab_tool_calls", ab_cost),
                     ("sample_sizes", ss), ("use_cases", uc)]:
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False)

    rew = aa[(aa.metric == "reward")].dropna(subset=["lift"])
    summary = {
        "runs": int(len(runs)),
        "tasks": int(runs.groupby("domain").task_id.nunique().sum()),
        "use_cases": int(len(uc)),
        "flip_rate": flips.to_dict("records"),
        "aa_reward_comparisons": int(len(rew)),
        "aa_reward_share_abs_lift_ge_20pct": float((rew.lift.abs() >= 0.2).mean()),
        "aa_tool_calls_share_abs_lift_ge_20pct": float(
            (aa[aa.metric == "tool_calls"].dropna(subset=["lift"]).lift.abs() >= 0.2).mean()),
        "ab_use_cases": int(len(ab)),
        "ab_use_cases_abs_rel_lift_ge_20pct": int((ab.rel_lift.abs() >= 0.2).sum()),
        "ab_real_naive": int(ab.real_naive.sum()),
        "ab_real_clustered": int(ab.real_clustered.sum()),
    }
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/raw")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    print(json.dumps(main(a.cache, a.out), indent=2))
