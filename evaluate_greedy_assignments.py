import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from profiling.initialize.initialize_agx_profiling import (
    get_LLM_profiling_data
)
from plot_training_assignment import (
    AssignmentRecorder,
    segment_labels
)
import runner.run_ppo_cot_v1 as runner


# ============================================================
# Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--contention",
    choices=["555", "666", "888"],
    required=True
)

parser.add_argument("--episodes", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()


# ============================================================
# Configuration
# ============================================================

configs = {
    "555": {
        "checkpoint": "unified_ppo_cot_graph1_555_dynamic_init.pt",
        "trace": "simulator/data/contention_log_20261215_153925.csv",
    },
    "666": {
        "checkpoint": "unified_ppo_cot_graph1_666_dynamic_init.pt",
        "trace": "simulator/data/contention_log_20261215_151129.csv",
    },
    "888": {
        "checkpoint": "unified_ppo_cot_graph1_888_dynamic_init.pt",
        "trace": "simulator/data/contention_log_20261215_131510.csv",
    },
}

config = configs[args.contention]

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

output_dir = Path("results/greedy_assignments")
output_dir.mkdir(parents=True, exist_ok=True)

prefix = output_dir / f"rl_cot_{args.contention}_dynamic_init"

profiling = get_LLM_profiling_data()

recorder = AssignmentRecorder(
    profiling,
    args.episodes
)

episode_tokens = []
episode_metadata = []

original_execute_episode = runner._execute_episode


# ============================================================
# Record final policy assignments
# ============================================================

def execute_with_assignments(
    agent,
    simulator,
    initial_state,
    *args,
    **kwargs
):

    recorder.begin_episode()

    kwargs["assignment_callback"] = recorder.record

    initial_bw = float(initial_state[0])
    initial_cloud_cost = float(initial_state[1])
    episode_offset = float(simulator.episode_offset)

    i, j, k, _ = simulator.get_contention_at_time(
        simulator.cumulative_time_seconds
        + simulator.episode_offset
    )

    latency_s = original_execute_episode(
        agent,
        simulator,
        initial_state,
        *args,
        **kwargs
    )

    recorder.end_episode()

    tokens = simulator.get_total_generated_tokens(True)
    episode_tokens.append(tokens)

    plan = agent.last_episode_plan

    episode_metadata.append({
        "initial_bandwidth_MBps": initial_bw,
        "initial_cloud_cost_ms": initial_cloud_cost,
        "initial_llama_contention": i,
        "initial_yolos_contention": j,
        "initial_bart_contention": k,
        "episode_offset_s": episode_offset,
        "execution_mode": plan.mode,
        "K": plan.k if plan.mode == "partitioned" else 1
    })

    # Evaluation does not need the rollout buffer
    agent.buffer.clear()

    return latency_s


runner._execute_episode = execute_with_assignments


# ============================================================
# Greedy evaluation
# ============================================================

try:

    with torch.no_grad():

        latencies, groups = runner.evaluate_ppo_cot(
            profiling_data=profiling,
            checkpoint_path=config["checkpoint"],
            num_episodes=args.episodes,
            total_pipelines=1,
            contention_trace_path=config["trace"],
            stochastic=False
        )

finally:

    runner._execute_episode = original_execute_episode


# ============================================================
# Save assignment history
# ============================================================

history_path, segments_path = recorder.save(prefix)

history = np.load(history_path, allow_pickle=False)
segments = np.load(segments_path, allow_pickle=False)

ids, labels = segment_labels(segments)

latencies = np.asarray(latencies, dtype=float)
tokens = np.asarray(episode_tokens, dtype=float)
groups = np.asarray(groups)

assert len(latencies) == len(tokens) == args.episodes
assert history.shape[0] == args.episodes
assert np.all(tokens > 0)

time_per_token = latencies / tokens


# ============================================================
# Assignment distribution
# ============================================================

print("\n" + "=" * 80)
print(f"FINAL TRAINED RL-COT POLICY: {args.contention}")
print("=" * 80)

print(f"Evaluation episodes: {args.episodes}")
print(f"Assignment matrix: {history.shape}")
print(
    "Unrecorded node slots (excluded):",
    np.count_nonzero(history == -1)
)

print("\nGreedy assignment distribution:")

summary = []

episode_df = pd.DataFrame(episode_metadata)

episode_df.insert(
    0, "episode",
    np.arange(1, args.episodes + 1)
)

episode_df["latency_ms"] = latencies
episode_df["generated_tokens"] = tokens
episode_df["time_per_token_ms"] = time_per_token

for segment_id, label in zip(ids, labels):

    values = history[:, segments == segment_id]

    edge = int(np.count_nonzero(values == 0))
    cloud = int(np.count_nonzero(values == 1))

    total = edge + cloud

    edge_pct = 100 * edge / total if total else 0
    cloud_pct = 100 * cloud / total if total else 0

    print(
        f"{label:10s}: "
        f"edge={edge}, cloud={cloud}, "
        f"edge={edge_pct:.2f}%, "
        f"cloud={cloud_pct:.2f}%"
    )

    summary.append({
        "model": label,
        "edge_count": edge,
        "cloud_count": cloud,
        "edge_pct": edge_pct,
        "cloud_pct": cloud_pct
    })

    name = label.lower().replace(" ", "_")

    episode_df[f"{name}_edge"] = np.sum(
        values == 0, axis=1
    )

    episode_df[f"{name}_cloud"] = np.sum(
        values == 1, axis=1
    )


# ============================================================
# Overall distribution
# ============================================================

total_edge = int(np.count_nonzero(history == 0))
total_cloud = int(np.count_nonzero(history == 1))

total_assignments = total_edge + total_cloud

print("\nOverall assignment distribution:")

print(
    f"Edge:  {total_edge} "
    f"({100 * total_edge / total_assignments:.2f}%)"
)

print(
    f"Cloud: {total_cloud} "
    f"({100 * total_cloud / total_assignments:.2f}%)"
)


# ============================================================
# Grouping distribution
# ============================================================

print("\nGrouping distribution:")

unique_k, k_counts = np.unique(
    groups,
    return_counts=True
)

for k_value, count in zip(unique_k, k_counts):

    print(
        f"K={int(k_value):3d}: "
        f"{count:5d} episodes "
        f"({100 * count / len(groups):.2f}%)"
    )

print("\nExecution mode distribution:")

print(
    episode_df["execution_mode"]
    .value_counts()
    .to_string()
)


# ============================================================
# Performance statistics
# ============================================================

print("\n" + "-" * 80)
print("PERFORMANCE")
print("-" * 80)

print(f"Mean latency:       {np.mean(latencies):.4f} ms")
print(f"Mean time/token:    {np.mean(time_per_token):.4f} ms")
print(f"Std time/token:     {np.std(time_per_token):.4f} ms")
print(f"P95 time/token:     {np.percentile(time_per_token, 95):.4f} ms")
print(f"Global time/token:  {latencies.sum()/tokens.sum():.4f} ms")
print(f"Mean groups:        {np.mean(groups):.4f}")

print("=" * 80)


# ============================================================
# Save CSV results
# ============================================================

summary_df = pd.DataFrame(summary)

summary_path = f"{prefix}_summary.csv"
episode_path = f"{prefix}_episodes.csv"

summary_df.to_csv(summary_path, index=False)
episode_df.to_csv(episode_path, index=False)


# ============================================================
# Plot assignment distribution
# ============================================================

x = np.arange(len(summary_df))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 4.5))

edge_bars = ax.bar(
    x - width / 2,
    summary_df["edge_pct"],
    width,
    label="Edge",
    color="#355C7D"
)

cloud_bars = ax.bar(
    x + width / 2,
    summary_df["cloud_pct"],
    width,
    label="Cloudlet",
    color="#6C9BCF"
)

ax.bar_label(
    edge_bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

ax.bar_label(
    cloud_bars,
    fmt="%.1f%%",
    padding=3,
    fontsize=9
)

ax.set_xticks(x)
ax.set_xticklabels(summary_df["model"])

ax.set_ylabel("Percentage of assignments (%)")

ax.set_title(
    f"RL-COT Greedy Assignment Distribution\n"
    f"Contention: {tuple(map(int, args.contention))} | "
    f"{args.episodes:,} episodes",
    fontweight="bold"
)

ax.set_ylim(0, 112)
ax.set_yticks(np.arange(0, 101, 20))

ax.legend(loc="upper center", ncol=2)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

plot_path = f"{prefix}_distribution.png"

fig.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"\nSummary saved: {summary_path}")
print(f"Episode statistics saved: {episode_path}")
print(f"Plot saved: {plot_path}")

