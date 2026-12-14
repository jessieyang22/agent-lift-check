import numpy as np
import pandas as pd
import pytest

from agent_lift_check import load, stats
from agent_lift_check.check import check


def test_use_case_labels_only_writes():
    acts = [{"name": "find_user_id_by_email"}, {"name": "get_order_details"},
            {"name": "return_delivered_order_items"}, {"name": "cancel_pending_order"}]
    assert load.use_case(acts) == "cancel_pending_order+return_delivered_order_items"
    assert load.use_case([{"name": "get_user_details"}]) == "info_only"
    assert load.use_case([]) == "info_only"


def test_run_features_skips_system_prompt():
    traj = [{"role": "system", "content": "x" * 1000},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
            {"role": "tool", "content": "{}"}]
    f = load.run_features(traj)
    assert f == {"tool_calls": 1, "assistant_turns": 1, "chars": 6}


def test_rel_lift():
    assert stats.rel_lift(0.5, 0.6) == pytest.approx(0.2)
    assert np.isnan(stats.rel_lift(0, 0.3))


def _fake_runs(p_by_task, trials, agent="a", seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for t, p in enumerate(p_by_task):
        for k in range(trials):
            rows.append({"agent": agent, "domain": "d", "task_id": t, "trial": k,
                         "reward": float(rng.random() < p), "use_case": "uc",
                         "tool_calls": 5, "assistant_turns": 3, "chars": 100})
    return pd.DataFrame(rows)


def test_flip_rate_deterministic_tasks_never_flip():
    runs = _fake_runs([0.0, 1.0, 0.0, 1.0], trials=6)
    assert stats.flip_rate(runs)["flip_rate"].iloc[0] == 0


def test_aa_lifts_zero_for_deterministic_agent():
    runs = _fake_runs([1.0] * 10, trials=4)
    aa = stats.aa_lifts(runs)
    assert (aa[aa.metric == "reward"].lift == 0).all()
    assert len(aa[aa.metric == "reward"]) == 6  # C(4,2) pairs


def test_paired_replay_never_needs_more_than_live():
    rng = np.random.default_rng(0)
    for _ in range(50):
        tp = rng.random(20)
        assert stats.n_paired_replay(tp) <= stats.n_live_traffic(tp) + 1e-9


def test_live_sample_size_textbook_value():
    # p=0.5 -> 0.6: 2*0.25*(2.80^2)/0.01 = 392
    assert stats.n_live_traffic(np.array([0.5])) == pytest.approx(392.4, abs=0.5)


def test_check_flags_real_and_noise():
    rng = np.random.default_rng(3)
    rows = []
    for t in range(40):
        rows += [{"use_case": "big", "task_id": t, "version": "before", "reward": float(rng.random() < 0.3)},
                 {"use_case": "big", "task_id": t, "version": "after", "reward": float(rng.random() < 0.95)}]
    for t in range(3):
        rows += [{"use_case": "tiny", "task_id": t, "version": v, "reward": 1.0} for v in ("before", "after")]
    out = check(pd.DataFrame(rows)).set_index("use_case")
    assert out.loc["big", "verdict"] == "real change"
    assert out.loc["tiny", "verdict"] == "too few tasks"


def test_clustered_ab_withholds_ci_for_tiny_use_cases():
    a = _fake_runs([0.2], trials=4, agent="A")
    b = _fake_runs([0.9], trials=4, agent="B", seed=2)
    out = stats.clustered_ab(pd.concat([a, b]), "A", "B")
    assert not out.real_clustered.iloc[0]
    assert np.isnan(out.ci_lo.iloc[0])
