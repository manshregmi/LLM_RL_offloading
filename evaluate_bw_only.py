import argparse
import random
import numpy as np
import pandas as pd
import torch

from profiling.initialize.initialize_agx_profiling import (
    get_LLM_profiling_data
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
# Checkpoint and trace configuration
# ============================================================

configs = {
    "555": {
        "checkpoint": "unified_ppo_cot_graph1_555_bw_only.pt",
        "trace": "simulator/data/contention_log_20261215_153925.csv",
    },
    "666": {
        "checkpoint": "unified_ppo_cot_graph1_666_bw_only.pt",
        "trace": "simulator/data/contention_log_20261215_151129.csv",
    },
    "888": {
        "checkpoint": "unified_ppo_cot_graph1_888_bw_only.pt",
        "trace": "simulator/data/contention_log_20261215_131510.csv",
    },
}

config = configs[args.contention]

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)


# ============================================================
# Collect generated tokens during evaluation
# ============================================================

episode_tokens = []
episode_modes = []
episode_offsets = []

original_execute = runner._execute_episode


def execute_with_tokens(agent, simulator, *args, **kwargs):

    episode_offsets.append(
        float(simulator.episode_offset)
    )

    latency_s = original_execute(
        agent,
        simulator,
        *args,
        **kwargs
    )

    episode_tokens.append(
        simulator.get_total_generated_tokens(True)
    )

    episode_modes.append(
        agent.last_episode_plan.mode
    )

    return latency_s


runner._execute_episode = execute_with_tokens


# ============================================================
# Greedy evaluation
# ============================================================

try:

    with torch.no_grad():

        latencies, groups = runner.evaluate_ppo_cot(
            profiling_data=get_LLM_profiling_data(),
            checkpoint_path=config["checkpoint"],
            num_episodes=args.episodes,
            total_pipelines=1,
            contention_trace_path=config["trace"],
            stochastic=False
        )

finally:

    runner._execute_episode = original_execute


# ============================================================
# Calculate metrics
# ============================================================

latencies = np.asarray(latencies, dtype=float)
tokens = np.asarray(episode_tokens, dtype=float)
groups = np.asarray(groups)

assert len(latencies) == len(tokens) == args.episodes
assert len(groups) == args.episodes
assert np.all(tokens > 0)

time_per_token = latencies / tokens

global_time_per_token = latencies.sum() / tokens.sum()


# ============================================================
# Print results
# ============================================================

print("\n" + "=" * 80)
print(f"GREEDY EVALUATION: RL-COT {args.contention} BW ONLY")
print("=" * 80)

print(f"Checkpoint:          {config['checkpoint']}")
print(f"Trace:               {config['trace']}")
print(f"Episodes:            {args.episodes}")
print(f"Seed:                {args.seed}")

print("\nLATENCY STATISTICS")
print("-" * 80)

print(f"Mean latency:        {latencies.mean():.4f} ms")
print(f"Std latency:         {latencies.std():.4f} ms")
print(f"Min latency:         {latencies.min():.4f} ms")
print(f"Max latency:         {latencies.max():.4f} ms")
print(f"Median latency:      {np.median(latencies):.4f} ms")
print(f"P95 latency:         {np.percentile(latencies,95):.4f} ms")

print("\nTOKEN STATISTICS")
print("-" * 80)

print(f"Mean tokens:         {tokens.mean():.4f}")
print(f"Mean time/token:     {time_per_token.mean():.4f} ms")
print(f"Std time/token:      {time_per_token.std():.4f} ms")
print(f"Min time/token:      {time_per_token.min():.4f} ms")
print(f"Max time/token:      {time_per_token.max():.4f} ms")
print(f"Median time/token:   {np.median(time_per_token):.4f} ms")
print(f"P95 time/token:      {np.percentile(time_per_token,95):.4f} ms")
print(f"Global time/token:   {global_time_per_token:.4f} ms")

print("\nGROUPING STATISTICS")
print("-" * 80)

print(f"Mean groups:         {groups.mean():.4f}")

unique_k, counts = np.unique(groups, return_counts=True)

for k, count in zip(unique_k, counts):
    print(
        f"K={int(k):3d}: {count:5d} episodes "
        f"({100*count/len(groups):.2f}%)"
    )

print("\nEXECUTION MODE DISTRIBUTION")
print("-" * 80)

for mode, count in pd.Series(episode_modes).value_counts().items():
    print(
        f"{mode:15s}: {count:5d} episodes "
        f"({100*count/args.episodes:.2f}%)"
    )


# ============================================================
# Save per-episode results
# ============================================================

output_path = (
    f"ppo_{args.contention}_bw_only_greedy_token_stats.csv"
)

pd.DataFrame({
    "episode": np.arange(1, len(latencies) + 1),
    "latency_ms": latencies,
    "generated_tokens": tokens,
    "time_per_token_ms": time_per_token,
    "groups": groups,
    "execution_mode": episode_modes,
    "episode_offset_s": episode_offsets
}).to_csv(output_path, index=False)

print("\n" + "=" * 80)
print(f"Results saved: {output_path}")
print("=" * 80)

