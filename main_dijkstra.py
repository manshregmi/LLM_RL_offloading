import argparse
from pathlib import Path

from profiling.initialize.initialize_agx_profiling import (
    get_LLM_profiling_data,
)

from profiling.initialize.initialize_graph2 import (
    get_graph2,
)

from profiling.initialize.initialize_graph3 import (
    get_graph3,
)

from baselines.dijkstra import (
    run_baseline,
)


IDLE_TRACE = (
    "simulator/data/"
    "contention_log_20261203_062427.csv"
)

MOVING_TRACE = (
    "simulator/data/"
    "contention_log_20260811_103925.csv"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--graph",
        choices=["graph1", "graph2", "graph3"],
        default="graph1",
    )

    parser.add_argument(
        "--environment",
        choices=["idle", "moving"],
        default="idle",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--pipelines",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max_expansions",
        type=int,
        default=500000,
    )

    parser.add_argument(
        "--trace",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--print_interval",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--debug",
        action="store_true",
    )

    parser.add_argument(
        "--show",
        action="store_true",
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Initialize graph
    # ---------------------------------------------------------

    if args.graph == "graph1":

        profiling = get_LLM_profiling_data()

    elif args.graph == "graph2":

        profiling = get_graph2()

    else:

        profiling = get_graph3()

    # ---------------------------------------------------------
    # Select trace
    # ---------------------------------------------------------

    if args.trace is not None:

        trace_path = args.trace

    elif args.environment == "idle":

        trace_path = IDLE_TRACE

    else:

        trace_path = MOVING_TRACE

    # ---------------------------------------------------------
    # Output directory
    # ---------------------------------------------------------

    output_dir = Path(
        "results/time_dependent_dijkstra"
    ) / (
        f"{args.graph}_{args.environment}"
        f"_p{args.pipelines}_ep{args.episodes}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    prefix = output_dir / (
        f"td_dijkstra_interval{args.interval:g}"
        f"_seed{args.seed}"
    )

    # ---------------------------------------------------------
    # Execute experiment
    # ---------------------------------------------------------

    run_baseline(
        profiling=profiling,
        contention_trace_path=trace_path,
        episodes=args.episodes,
        total_pipelines=args.pipelines,
        interval_s=args.interval,
        seed=args.seed,
        max_expansions=args.max_expansions,
        output_prefix=str(prefix),
        print_interval=args.print_interval,
        debug=args.debug,
        show=args.show,
    )


if __name__ == "__main__":
    main()