"""Train PPO-COT and plot the assignments actually recorded during training."""
import argparse
from pathlib import Path

from profiling.initialize.initialize_agx_profiling import get_LLM_profiling_data
from profiling.initialize.initialize_graph2 import get_graph2
from profiling.initialize.initialize_graph3 import get_graph3
from runner.run_ppo_cot_v1 import train_ppo_cot, IDLE_TRACE, MOVING_TRACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', choices=['graph1', 'graph2', 'graph3'], default='graph1')
    parser.add_argument('--environment', choices=['idle', 'moving'], default='idle')
    parser.add_argument('--episodes', type=int, default=10000)
    parser.add_argument('--pipelines', type=int, default=1)
    parser.add_argument('--batch_episodes', type=int, default=8)
    parser.add_argument('--checkpoint_path', default=None)
    parser.add_argument('--contention_trace_path', '--contention-trace-path', default=None,
                        help='Explicit CSV path for a newly generated contention trace')
    args = parser.parse_args()
    if min(args.episodes, args.pipelines, args.batch_episodes) < 1:
        parser.error('Episode, pipeline and batch counts must be positive.')
    checkpoint = args.checkpoint_path or (
        f'unified_ppo_cot_{args.graph}_{args.environment}_training_dist_p{args.pipelines}.pt'
    )
    if Path(checkpoint).exists():
        parser.error(f'Checkpoint already exists: {checkpoint}. Choose a new --checkpoint_path for fresh training.')
    loader = {'graph1': get_LLM_profiling_data, 'graph2': get_graph2, 'graph3': get_graph3}[args.graph]
    trace = args.contention_trace_path or (IDLE_TRACE if args.environment == 'idle' else MOVING_TRACE)
    if not Path(trace).is_file():
        parser.error(f'Contention trace not found: {trace}')
    train_ppo_cot(
        profiling_data=loader(),
        episodes=args.episodes,
        total_pipelines=args.pipelines,
        batch_episodes=args.batch_episodes,
        checkpoint_path=checkpoint,
        contention_trace_path=trace,
        record_assignments=True,
        resume=False,
        environment=args.environment,
    )


if __name__ == '__main__':
    main()
