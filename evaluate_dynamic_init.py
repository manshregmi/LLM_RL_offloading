import argparse
import numpy as np
import pandas as pd
import random
import torch

from profiling.initialize.initialize_agx_profiling import get_LLM_profiling_data
import runner.run_ppo_cot_v1 as runner

parser = argparse.ArgumentParser()
parser.add_argument("--contention", choices=["555", "666", "888"], required=True)
parser.add_argument("--episodes", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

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

episode_tokens = []
original_execute_episode = runner._execute_episode

def execute_with_tokens(agent, simulator, *args, **kwargs):
    latency_s = original_execute_episode(
        agent, simulator, *args, **kwargs
    )

    tokens = simulator.get_total_generated_tokens(True)
    episode_tokens.append(tokens)

    return latency_s

runner._execute_episode = execute_with_tokens

try:
    with torch.no_grad():
        latencies, groups = runner.evaluate_ppo_cot(
            profiling_data=get_LLM_profiling_data(),
            checkpoint_path=config["checkpoint"],
            num_episodes=args.episodes,
            total_pipelines=1,
            contention_trace_path=config["trace"],
            stochastic=False,
        )
finally:
    runner._execute_episode = original_execute_episode

latencies = np.asarray(latencies, dtype=float)
tokens = np.asarray(episode_tokens, dtype=float)
groups = np.asarray(groups)

assert len(latencies) == len(tokens) == args.episodes
assert np.all(tokens > 0)

time_per_token = latencies / tokens

print("\n" + "=" * 80)
print(f"CORRECTED RL-COT EVALUATION ({args.contention})")
print("=" * 80)

print(f"Episodes:              {args.episodes}")
print(f"Mean latency:          {np.mean(latencies):.4f} ms")
print(f"Std latency:           {np.std(latencies):.4f} ms")
print(f"Mean generated tokens: {np.mean(tokens):.4f}")
print(f"Mean groups:           {np.mean(groups):.4f}")

print("-" * 80)
print("TIME PER TOKEN")
print("-" * 80)

print(f"Mean time/token:       {np.mean(time_per_token):.4f} ms")
print(f"Std time/token:        {np.std(time_per_token):.4f} ms")
print(f"Min time/token:        {np.min(time_per_token):.4f} ms")
print(f"Max time/token:        {np.max(time_per_token):.4f} ms")
print(f"Median time/token:     {np.median(time_per_token):.4f} ms")
print(f"P95 time/token:        {np.percentile(time_per_token, 95):.4f} ms")
print(f"Global time/token:     {np.sum(latencies)/np.sum(tokens):.4f} ms")

print("=" * 80)

df = pd.DataFrame({
    "episode": np.arange(1, len(latencies) + 1),
    "latency_ms": latencies,
    "generated_tokens": tokens,
    "time_per_token_ms": time_per_token,
    "groups": groups,
})

output = f"ppo_{args.contention}_dynamic_init_greedy_token_stats.csv"
df.to_csv(output, index=False)

print(f"Results saved to: {output}")
