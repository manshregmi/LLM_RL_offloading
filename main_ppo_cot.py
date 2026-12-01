"""
Main execution script — Unified PPO-COT with full vs no_vote ablation.

    # Full mode (with majority vote) — baseline
    python main_ppo_cot.py --graph graph1 --episodes 5000 --skip_baselines --grouping_mode full

    # No-vote ablation (grouping kept, vote removed)
    python main_ppo_cot.py --graph graph1 --episodes 5000 --skip_baselines --grouping_mode no_vote

    # Smoke test (1 episode, no eval)
    python main_ppo_cot.py --graph graph1 --episodes 1 --skip_baselines --skip_eval --grouping_mode no_vote
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from profiling.initialize.initialize_agx_profiling import get_LLM_profiling_data
from profiling.initialize.initialize_graph2 import get_graph2
from profiling.initialize.initialize_graph3 import get_graph3
from runner.run_ppo_cot import train_ppo_cot, evaluate_ppo_cot
from baselines.hurustic_baselines import run_scheduler


def load_profiling(graph: str):
    if graph == "graph1":
        return get_LLM_profiling_data()
    if graph == "graph2":
        return get_graph2()
    if graph == "graph3":
        return get_graph3()
    raise ValueError(f"Unknown graph: {graph}")


def moving_average(data, window):
    return np.convolve(data, np.ones(window) / window, mode="valid")


def plot_convergence_curve(values, window=200, title="", xlabel="Episode",
                           ylabel="Latency (ms)", save_path=None):
    plt.figure(figsize=(10, 6))
    smoothed = moving_average(values, window)
    smoothed_eps = np.arange(window - 1, len(values))
    plt.plot(smoothed_eps, smoothed, linewidth=2,
             label=f"Moving avg (window={window})")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def run_baseline_comparison(profiling_data, episodes=100):
    print("\n" + "=" * 80)
    print("RUNNING BASELINE SCHEDULERS")
    print("=" * 80)
    results = {}
    for name in ("random", "all_edge", "all_cloud"):
        print(f"\n📊 {name} scheduler")
        avg_latency, avg_reward, _ = run_scheduler(
            profiling_data=profiling_data,
            episodes=episodes,
            scheduler_type=name,
        )
        results[name] = {"latency_ms": avg_latency, "reward": avg_reward}

    print("\n" + "=" * 80)
    print("BASELINE COMPARISON SUMMARY")
    print("=" * 80)
    print(f"{'Scheduler':<15} {'Latency (ms)':<15} {'Reward':<15}")
    print("-" * 45)
    for name, r in results.items():
        print(f"{name:<15} {r['latency_ms']:<15.2f} {r['reward']:<15.2f}")
    print("=" * 80)
    return results


def compare_with_ppo_cot(ppo_latency_ms, baseline_results):
    print("\n" + "=" * 80)
    print("PPO-COT vs BASELINES")
    print("=" * 80)
    print(f"{'Method':<15} {'Latency (ms)':<15} {'Improvement':<20}")
    print("-" * 65)
    print(f"{'PPO-COT':<15} {ppo_latency_ms:<15.2f} {'--':<20}")
    for name, r in baseline_results.items():
        base_lat = r["latency_ms"]
        if base_lat <= 0:
            continue
        improvement = ((base_lat - ppo_latency_ms) / base_lat) * 100.0
        print(f"{name:<15} {base_lat:<15.2f} {improvement:+.1f}%")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", choices=["graph1", "graph2", "graph3"],
                        default="graph2")
    parser.add_argument("--grouping_mode", choices=["full", "no_vote"],
                        default="full",
                        help="'full' = with majority vote, "
                             "'no_vote' = grouped but single-sample action")
    parser.add_argument("--episodes", type=int, default=50000)
    parser.add_argument("--baseline_episodes", type=int, default=100)
    parser.add_argument("--batch_episodes", type=int, default=8)
    parser.add_argument("--pipelines", type=int, nargs="+", default=[1])
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    args = parser.parse_args()

    profiling_data = load_profiling(args.graph)
    print("=" * 80)
    print(f"LOADED {args.graph.upper()}   [mode={args.grouping_mode}]")
    print("=" * 80)
    print(f"  layers:      {len(profiling_data.layers)}")
    print(f"  edge devices: {profiling_data.numberOfEdgeDevice}")
    print(f"  RTT:          {profiling_data.rtt}ms")
    print(f"  graph_index:  {profiling_data.graph_index}")
    print("=" * 80)

    baseline_results = {} if args.skip_baselines else run_baseline_comparison(
        profiling_data=profiling_data,
        episodes=args.baseline_episodes,
    )

    pipeline_overheads = []
    for n in args.pipelines:
        print("\n" + "=" * 80)
        print(f"TRAINING UNIFIED PPO-COT  "
              f"[mode={args.grouping_mode}, pipelines={n}]")
        print("=" * 80)

        agent, latencies_ms, groups_per_ep, overheads = train_ppo_cot(
            profiling_data=profiling_data,
            episodes=args.episodes,
            is_test=False,
            verbose=True,
            total_pipelines=n,
            grouping_mode=args.grouping_mode,
            batch_episodes=args.batch_episodes,
            checkpoint_path=args.checkpoint_path,
        )
        pipeline_overheads.append(float(np.mean(overheads)))

        ppo_avg = float(np.mean(latencies_ms[-100:])) if len(latencies_ms) >= 100 \
                  else float(np.mean(latencies_ms))
        print(f"\nPPO-COT final (last 100): {ppo_avg:.2f} ms")
        if baseline_results:
            compare_with_ppo_cot(ppo_avg, baseline_results)

        plot_convergence_curve(
            latencies_ms,
            window=min(200, max(10, len(latencies_ms) // 10)),
            title=f"PPO-COT latency ({args.graph}, "
                  f"mode={args.grouping_mode}, pipelines={n})",
            ylabel="Latency (ms)",
            save_path=f"ppo_cot_latency_{args.graph}_{args.grouping_mode}_p{n}.png",
        )

    if not args.skip_eval:
        print("\n" + "=" * 80)
        print(f"GREEDY EVALUATION  [mode={args.grouping_mode}]")
        print("=" * 80)
        for n in args.pipelines:
            eval_lats, _ = evaluate_ppo_cot(
                profiling_data=profiling_data,
                checkpoint_path=args.checkpoint_path,
                num_episodes=100,
                total_pipelines=n,
                grouping_mode=args.grouping_mode,
            )
            print(f"  pipelines={n}: mean latency {np.mean(eval_lats):.2f} ms "
                  f"(±{np.std(eval_lats):.2f})")

    print("\n" + "=" * 80)
    print("PIPELINE OVERHEADS")
    print("=" * 80)
    for n, oh in zip(args.pipelines, pipeline_overheads):
        print(f"  pipelines={n}: {oh*1000:.4f} ms/episode")
    print("=" * 80)


if __name__ == "__main__":
    main()