"""Load tau-bench historical trajectories into a flat per-run table.

Source: sierra-research/tau-bench (MIT), historical_trajectories/ at a pinned commit.
Each run is one agent conversation on one task in one trial. We keep only
derived numbers (reward, use case, tool calls, turns, characters), never the text.
"""
from __future__ import annotations

import ast
import json
import os
import urllib.request

import pandas as pd

COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"
BASE = f"https://raw.githubusercontent.com/sierra-research/tau-bench/{COMMIT}/historical_trajectories/"
FILES = {
    ("gpt-4o", "retail"): "gpt-4o-retail.json",
    ("gpt-4o", "airline"): "gpt-4o-airline.json",
    ("claude-3.5-sonnet-new", "retail"): "sonnet-35-new-retail.json",
    ("claude-3.5-sonnet-new", "airline"): "sonnet-35-new-airline.json",
}

# Tool names that only read state. Everything else changes the world and
# defines what job the user wanted done.
READ_PREFIXES = ("get_", "find_", "list_", "search_", "calculate", "think")


def use_case(actions: list[dict]) -> str:
    """Label a task by the write actions its ground-truth solution needs.

    e.g. ['exchange_delivered_order_items'] -> 'exchange_delivered_order_items'.
    Multiple distinct writes are joined with '+'. No writes -> 'info_only'.
    """
    writes = sorted({a["name"] for a in actions if not a["name"].startswith(READ_PREFIXES)})
    return "+".join(writes) if writes else "info_only"


def _as_obj(x):
    if isinstance(x, (dict, list)):
        return x
    if x in (None, "None"):
        return None
    try:
        return ast.literal_eval(x)
    except Exception:
        try:
            return json.loads(x)
        except Exception:
            return None


def run_features(traj: list[dict]) -> dict:
    """Cost and latency proxies from a trajectory (no text kept)."""
    n_tool = sum(1 for m in traj if m.get("role") == "tool")
    n_asst = sum(1 for m in traj if m.get("role") == "assistant")
    n_chars = sum(len(str(m.get("content") or "")) for m in traj if m.get("role") != "system")
    return {"tool_calls": n_tool, "assistant_turns": n_asst, "chars": n_chars}


def fetch(cache_dir: str) -> dict:
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for key, fname in FILES.items():
        p = os.path.join(cache_dir, fname)
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE + fname, p)
        paths[key] = p
    return paths


def load_runs(cache_dir: str) -> pd.DataFrame:
    rows = []
    for (agent, domain), path in fetch(cache_dir).items():
        for r in json.load(open(path)):
            info = _as_obj(r["info"]) or {}
            task = info.get("task", {})
            rows.append({
                "agent": agent,
                "domain": domain,
                "task_id": int(r["task_id"]),
                "trial": int(r["trial"]),
                "reward": float(r["reward"]),
                "use_case": use_case(task.get("actions", [])),
                **run_features(r["traj"]),
            })
    return pd.DataFrame(rows)
