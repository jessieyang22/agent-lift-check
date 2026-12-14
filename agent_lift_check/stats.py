"""Noise floor, A/B lift with task-clustered intervals, and sample-size math."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

Z_A = 1.959964  # two-sided 5%
Z_B = 0.841621  # 80% power
METRICS = ["reward", "tool_calls", "chars"]


def rel_lift(before: float, after: float) -> float:
    """Relative change after vs before. NaN when before is 0."""
    if before == 0:
        return float("nan")
    return (after - before) / before


def flip_rate(runs: pd.DataFrame) -> pd.DataFrame:
    """Share of tasks where the SAME agent both passed and failed across reruns."""
    g = runs.groupby(["agent", "domain", "task_id"])["reward"].agg(["min", "max"])
    g["flips"] = (g["min"] < 1) & (g["max"] > 0)
    out = g.groupby(["agent", "domain"])["flips"].agg(["mean", "size"]).reset_index()
    return out.rename(columns={"mean": "flip_rate", "size": "tasks"})


def aa_lifts(runs: pd.DataFrame, min_runs: int = 1) -> pd.DataFrame:
    """A/A test: same agent, same tasks, no change. Compare trial i ('before')
    with trial j ('after') for every pair i<j, per use case and metric.
    Every lift here is pure rerun noise."""
    rows = []
    for (agent, domain), df in runs.groupby(["agent", "domain"]):
        trials = sorted(df["trial"].unique())
        for i, j in itertools.combinations(trials, 2):
            a = df[df.trial == i].set_index("task_id")
            b = df[df.trial == j].set_index("task_id")
            for uc, idx in a.groupby("use_case").groups.items():
                if len(idx) < min_runs:
                    continue
                for m in METRICS:
                    rows.append({
                        "agent": agent, "domain": domain, "use_case": uc,
                        "n": len(idx), "pair": f"{i}-{j}", "metric": m,
                        "before": a.loc[idx, m].mean(), "after": b.loc[idx, m].mean(),
                    })
    out = pd.DataFrame(rows)
    out["lift"] = [rel_lift(x, y) for x, y in zip(out.before, out.after)]
    return out


def noise_summary(aa: pd.DataFrame, threshold: float = 0.20) -> pd.DataFrame:
    """Share of A/A comparisons whose |lift| crosses the threshold, by size bucket."""
    d = aa.dropna(subset=["lift"]).copy()
    d["size"] = pd.cut(d["n"], [0, 5, 10, 20, 1000], labels=["1-5", "6-10", "11-20", "21+"])
    d["big"] = d["lift"].abs() >= threshold
    return (d.groupby(["metric", "size"], observed=True)
             .agg(comparisons=("big", "size"), share_over=("big", "mean"),
                  median_abs_lift=("lift", lambda s: s.abs().median()))
             .reset_index())


def clustered_ab(runs: pd.DataFrame, agent_a: str, agent_b: str, metric: str = "reward",
                 trials: int | None = None, n_boot: int = 4000, seed: int = 0,
                 min_tasks: int = 5) -> pd.DataFrame:
    """Per use case, compare agent_b to agent_a on the same tasks.
    Each task's score is its mean over trials; bootstrap resamples TASKS
    (not runs), because reruns of one task are not independent evidence."""
    rng = np.random.default_rng(seed)
    if trials is not None:
        runs = runs[runs.trial < trials]
    rows = []
    for (domain, uc), df in runs.groupby(["domain", "use_case"]):
        t = df.pivot_table(index="task_id", columns="agent", values=metric, aggfunc="mean")
        if agent_a not in t or agent_b not in t:
            continue
        t = t[[agent_a, agent_b]].dropna()
        n = len(t)
        a, b = t[agent_a].to_numpy(), t[agent_b].to_numpy()
        diff = b.mean() - a.mean()
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = b[idx].mean(1) - a[idx].mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        if n < min_tasks:  # too few tasks for a task-level interval to mean anything
            lo, hi = float("nan"), float("nan")
        # naive interval that treats every run as independent (the common mistake)
        ra = df[df.agent == agent_a][metric].to_numpy()
        rb = df[df.agent == agent_b][metric].to_numpy()
        se_naive = math.sqrt(ra.var(ddof=1) / len(ra) + rb.var(ddof=1) / len(rb)) if min(len(ra), len(rb)) > 1 else float("nan")
        rows.append({
            "domain": domain, "use_case": uc, "tasks": n,
            "runs_a": len(ra), "runs_b": len(rb),
            f"{metric}_a": a.mean(), f"{metric}_b": b.mean(),
            "diff": diff, "rel_lift": rel_lift(a.mean(), b.mean()),
            "ci_lo": lo, "ci_hi": hi,
            "real_clustered": bool(n >= min_tasks and (lo > 0 or hi < 0)),
            "naive_lo": diff - 1.96 * se_naive, "naive_hi": diff + 1.96 * se_naive,
            "real_naive": bool(diff - 1.96 * se_naive > 0 or diff + 1.96 * se_naive < 0),
        })
    return pd.DataFrame(rows)


def n_live_traffic(task_p: np.ndarray, lift: float = 0.20) -> float:
    """Runs PER VERSION to detect a relative lift in pass rate when before and
    after see different, fresh tasks (live production traffic). Each run's
    variance is the marginal p(1-p), which includes the spread BETWEEN tasks.
    Two-sided 5%, 80% power, variance taken at the baseline."""
    task_p = np.asarray(task_p, dtype=float)
    p = task_p.mean()
    delta = lift * p
    return (Z_A + Z_B) ** 2 * 2 * p * (1 - p) / delta ** 2


def n_paired_replay(task_p: np.ndarray, lift: float = 0.20) -> float:
    """Task replays PER VERSION to detect the same lift when the same tasks
    are replayed on both versions. Between-task spread cancels, leaving only
    rerun noise mean(p_i(1-p_i)). Same test, power, and delta as above."""
    task_p = np.asarray(task_p, dtype=float)
    p = task_p.mean()
    delta = lift * p
    within = (task_p * (1 - task_p)).mean()
    return (Z_A + Z_B) ** 2 * 2 * within / delta ** 2


def sample_sizes(runs: pd.DataFrame, agent: str, lift: float = 0.20,
                 min_tasks: int = 5) -> pd.DataFrame:
    rows = []
    for (domain, uc), df in runs[runs.agent == agent].groupby(["domain", "use_case"]):
        tp = df.groupby("task_id")["reward"].mean().to_numpy()
        p = tp.mean()
        if len(tp) < min_tasks or p <= 0 or p >= 1:
            continue
        rows.append({
            "domain": domain, "use_case": uc, "tasks": len(tp), "pass_rate": p,
            "share_tasks_flaky": float(((tp > 0) & (tp < 1)).mean()),
            "runs_per_version_live": math.ceil(n_live_traffic(tp, lift)),
            "replays_per_version_paired": math.ceil(n_paired_replay(tp, lift)),
            "lift_possible": bool(p * (1 + lift) <= 1),
        })
    return pd.DataFrame(rows)
