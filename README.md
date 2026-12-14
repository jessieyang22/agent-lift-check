# agent-lift-check

How big does a change in an AI agent's per-use-case numbers have to be before it is real and not just rerun noise?

This repo measures that noise floor on public agent traces, then gives a small tool that checks your own before/after runs per use case.

## Why this exists

[Papaya](https://papaya.fyi/) (YC Fall 2026, San Francisco) is an optimization engine for production AI agents. Per its [YC company page](https://www.ycombinator.com/companies/papaya) and [launch post](https://www.ycombinator.com/launches/U2g-papaya-continuous-optimization-for-your-ai-agents), teams stream traces through an SDK. Papaya groups runs by the job the agent is doing (for example refund requests), checks each use case against 200+ failure patterns for quality, cost, and latency, ranks fixes by expected impact, opens pull requests for approved fixes, and then watches whether each improvement holds.

That last step is a statistics problem. LLM agents are not deterministic. Rerun the same agent on the same task and it can pass once and fail the next time. Group runs into use cases with only a handful of tasks each, and the per-use-case pass rate can swing a lot with nothing changed. This repo puts numbers on that swing, using public data, and shows how to size a before/after check so the "it held" call is trustworthy.

## Data

[tau-bench](https://github.com/sierra-research/tau-bench) (Sierra, MIT license) publishes full trajectories for two agents on two simulated customer-service domains, with each task rerun several times:

| agent | domain | tasks | reruns per task | runs |
|---|---|---|---|---|
| gpt-4o | retail | 115 | 4 | 460 |
| gpt-4o | airline | 50 | 4 | 200 |
| claude-3.5-sonnet (new) | retail | 115 | 8 | 920 |
| claude-3.5-sonnet (new) | airline | 50 | 8 | 400 |

Total 1,980 runs over 165 tasks. Pass/fail (reward 0 or 1) is tau-bench's own grader, which checks the final database state.

**Use cases.** Each task is labeled by the write actions its ground-truth solution needs (for example `return_delivered_order_items` or `cancel_pending_order`). Read-only lookups are ignored. Tasks with no writes are `info_only`. That gives 36 use cases. Only 10 of them have 5 or more tasks, which is realistic for production traffic, where a few jobs dominate and there is a long tail.

**Cost and latency proxies.** Tool calls per run and conversation characters per run (system prompt excluded). tau-bench does not log wall-clock latency or tokens for every run, so these are proxies.

`data/runs.csv` keeps only these derived numbers. No conversation text is redistributed (see `NOTICE`).

## Results

All numbers below come from `python -m agent_lift_check.run` and are saved in `results/`.

### 1. The same agent flips on the same task a lot

Share of tasks where one agent both passed and failed across its reruns, with nothing changed (`results/flip_rate.csv`):

| agent | retail | airline |
|---|---|---|
| gpt-4o (4 reruns) | 43% of 115 tasks | 52% of 50 tasks |
| claude-3.5-sonnet (8 reruns) | 58% of 115 tasks | 64% of 50 tasks |

More reruns catch more flips, which is part of why the 8-rerun agent shows higher rates.

### 2. A/A test: 20%+ "improvements" show up with nothing changed

For every pair of reruns (trial i as "before", trial j as "after") of the same agent, compute each use case's relative change. Every one of these is pure noise. Share of comparisons with a relative swing of 20% or more (`results/aa_lifts.csv`, `results/noise_floor.csv`):

| use cases with | comparisons | pass rate swings 20%+ | tool calls swing 20%+ | characters swing 20%+ |
|---|---|---|---|---|
| 5+ tasks | 339 | 41.6% | 10.6% | 13.8% |
| 10+ tasks | 136 | 30.9% | n/a | n/a |

Basis: comparisons are (agent, domain, rerun pair, use case) cells, 6 rerun pairs for gpt-4o and 28 for Sonnet. Tool-call and character shares are for use cases with 5+ tasks.

Worst single case: Claude 3.5 Sonnet on the 25 retail `exchange_delivered_order_items` tasks went from 52% pass (trial 3) to 80% pass (trial 6). That is a 54% relative "improvement" with no change at all. On that use case, 11 of the 28 rerun pairs (39%) moved 20% or more.

Takeaway: cost-side metrics (tool calls, length) are far steadier than pass rate. A 20% cost or latency change on a use case with 5+ tasks is usually real. A 20% quality change usually needs more evidence.

### 3. A real change: swap the model

Treat gpt-4o as "before" and Claude 3.5 Sonnet (first 4 reruns, to match) as "after". This is a much bigger change than most prompt fixes. Per use case with 5+ tasks, with a 95% interval from resampling tasks (paired by task, `results/ab_reward.csv`):

- 4 of 10 use cases moved 20% or more in pass rate.
- Only 1 of those 4 cleared its interval: `modify_pending_order_address+modify_pending_order_items` (7 tasks) went from 14% to 79% (interval +46 to +82 points).
- `return_delivered_order_items` (19 tasks) moved +20% (65% to 78%) but the interval ran from -7 to +34 points, so it can't be called.
- On tool calls, 4 of 10 use cases showed a change that cleared the interval, including airline `info_only` (+41%, 3.7 to 5.2 calls per run).

### 4. How many runs a 20% check needs, and how to cut it

For Claude 3.5 Sonnet, runs per version needed to detect a 20% relative lift in pass rate (5% two-sided test, 80% power, `results/sample_sizes.csv`):

| use case | tasks | pass rate | live traffic (fresh tasks each side) | paired replay (same tasks both sides) | cut |
|---|---|---|---|---|---|
| retail return_delivered_order_items | 19 | 78% | 114 | 40 | 65% |
| retail cancel_pending_order | 8 | 77% | 121 | 57 | 53% |
| retail modify_pending_order_items | 14 | 62% | 236 | 126 | 47% |
| retail exchange_delivered_order_items | 25 | 69% | 177 | 113 | 36% |
| airline cancel_reservation | 5 | 30% | 916 | 682 | 26% |

Across the 10 use cases with 5+ tasks, replaying the same tasks on the old and new version cuts the runs needed by 10% to 65% (median 41%). It works because pairing cancels the difference between easy and hard tasks and leaves only rerun noise. Low pass-rate use cases are the most expensive to verify, because a 20% relative lift on 30% is only 6 points.

## The tool

Check your own before/after runs. CSV columns: `use_case`, `task_id`, `version` (`before` or `after`), plus any numeric metric (`reward`, cost, latency, tool calls).

```bash
python -m agent_lift_check.check examples/retail_aa_same_agent.csv --metric reward --lift 0.2
```

For each use case it prints the relative lift, a 95% interval from resampling tasks (paired when the same tasks ran on both sides), a verdict (`real change`, `within noise`, or `too few tasks` when under 5 tasks), and how many tasks would be needed to confirm a lift of the given size.

Two example inputs are in `examples/`:

- `retail_aa_same_agent.csv` is Claude 3.5 Sonnet trial 0 vs trial 1, nothing changed. It shows `modify_pending_order_items` "up" 22% and `modify_pending_order_address+modify_pending_order_items` "up" 50%, and the tool marks both as within noise.
- `retail_ab_model_swap.csv` is gpt-4o vs Claude 3.5 Sonnet. The tool marks one use case as a real change.

## How this could plug into a trace-based optimizer

- Before calling a fix "held", compare the use case's lift to its own A/A noise band, which you can measure for free by replaying a sample of unchanged runs.
- Prefer paired replay of the same tasks for the verification step, and replay each task several times when a use case has few tasks.
- Treat cost and latency changes and quality changes differently. Cost metrics settle with far fewer runs.
- Hold back a verdict on tail use cases (under about 5 tasks) and pool them with a related use case instead.

## How to run

```bash
pip install -r requirements.txt
python -m agent_lift_check.run      # downloads the 4 tau-bench files (~50 MB) to data/raw/ at a pinned commit, writes results/
python -m pytest -q tests           # 9 tests
```

## Limits

- tau-bench is a simulated benchmark with an LLM-played user. Part of the rerun noise comes from the simulated user, not only the agent. Production noise could be higher or lower.
- Use cases here come from ground-truth actions. A production system has to infer the use case from the trace, which adds its own error.
- Two agents, two domains, and 4 to 8 reruns per task. The flip rate grows with reruns, so the 4-rerun and 8-rerun numbers are not directly comparable.
- Tool calls and characters stand in for cost and latency. They are not dollars or seconds.
- The sample-size math assumes independent reruns and uses baseline variance on both sides. It is a planning number, not an exact one.
- The model-swap comparison uses 2024 models. It is an example of a large change, not a claim about current models.
