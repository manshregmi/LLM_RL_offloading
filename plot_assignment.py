
"""Plot graph-independent assignment distribution using stochastic inference."""

import argparse
from collections import defaultdict, Counter

import numpy as np
import matplotlib.pyplot as plt

from profiling.initialize.initialize_agx_profiling import get_LLM_profiling_data
from profiling.initialize.initialize_graph2 import get_graph2
from profiling.initialize.initialize_graph3 import get_graph3

from runner.run_ppo_cot_v1 import (
    evaluate_ppo_cot,
    IDLE_TRACE,
    MOVING_TRACE,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
NUM_EPISODES = 100

SEGMENT_NAMES = {
    0: "YOLOS",
    1: "LLAMA 1",
    2: "LLAMA 2",
    3: "BART",
}


# ---------------------------------------------------------
# Graph Selection
# ---------------------------------------------------------
def load_profiling(graph):

    graph_loaders = {
        "graph1": get_LLM_profiling_data,
        "graph2": get_graph2,
        "graph3": get_graph3,
    }

    if graph not in graph_loaders:
        raise ValueError(f"Unsupported graph: {graph}")

    return graph_loaders[graph]()


# ---------------------------------------------------------
# Dynamic Segment Mapping
# ---------------------------------------------------------
def build_segment_mapping(profiling_data):

    mapping = {}

    for boundary in profiling_data.model_boundary_layers:

        # Supports both:
        # (start, end, segments)
        # (start, end, segments, models)

        start_layer, end_layer, segments = boundary[:3]

        for layer in range(start_layer, end_layer + 1):

            for node, segment in enumerate(segments):

                key = (layer, node)
                segment = int(segment)

                if key in mapping and mapping[key] != segment:
                    raise ValueError(
                        f"Conflicting segment mapping for {key}"
                    )

                mapping[key] = segment

    if not mapping:
        raise RuntimeError("No model segment boundaries found.")

    return mapping


def get_segment_name(segment_id):

    return SEGMENT_NAMES.get(
        segment_id,
        f"Segment {segment_id}",
    )


# ---------------------------------------------------------
# Collect Assignments
# ---------------------------------------------------------
def collect_assignments(
    graph,
    checkpoint_path,
    num_episodes=NUM_EPISODES,
    total_pipelines=1,
    contention_trace_path=IDLE_TRACE,
):

    profiling_data = load_profiling(graph)

    segment_mapping = build_segment_mapping(profiling_data)

    counts = defaultdict(lambda: {0: 0, 1: 0})

    segment_ids = sorted(set(segment_mapping.values()))

    print("\nGraph segment mapping:")

    for segment_id in segment_ids:

        n_nodes = sum(
            seg == segment_id
            for seg in segment_mapping.values()
        )

        print(
            f"{get_segment_name(segment_id):12s}: "
            f"{n_nodes} nodes"
        )

    def record(layer, action_matrix):

        layer = int(layer)

        for node, (recorded_layer, action) in enumerate(action_matrix):

            if recorded_layer != layer or action not in (0, 1):

                raise RuntimeError(
                    f"Invalid action matrix at layer {layer}"
                )

            key = (layer, node)

            if key not in segment_mapping:

                raise ValueError(
                    f"Unmapped node {key} in {graph}"
                )

            segment_id = segment_mapping[key]

            counts[segment_id][int(action)] += 1

    latencies, groups = evaluate_ppo_cot(
        profiling_data=profiling_data,
        checkpoint_path=checkpoint_path,
        num_episodes=num_episodes,
        total_pipelines=total_pipelines,
        contention_trace_path=contention_trace_path,
        assignment_callback=record,
        stochastic=True,
    )

    print(f"\nMean latency: {np.mean(latencies):.2f} ms")
    print(f"Latency std: {np.std(latencies):.2f} ms")

    print(
        f"K distribution: "
        f"{dict(sorted(Counter(groups).items()))}"
    )

    print("\nAssignment counts:")

    total_edge = 0
    total_cloud = 0

    for segment_id in segment_ids:

        edge = counts[segment_id][0]
        cloud = counts[segment_id][1]

        total = edge + cloud

        if total == 0:

            raise RuntimeError(
                f"No executed nodes recorded for "
                f"{get_segment_name(segment_id)}"
            )

        total_edge += edge
        total_cloud += cloud

        print(
            f"{get_segment_name(segment_id):12s}: "
            f"edge={edge}, "
            f"cloud={cloud}, "
            f"edge={100 * edge / total:.1f}%, "
            f"cloud={100 * cloud / total:.1f}%"
        )

    total_assignments = total_edge + total_cloud

    print("\nOverall assignment distribution:")

    print(
        f"Edge:  "
        f"{100 * total_edge / total_assignments:.2f}%"
    )

    print(
        f"Cloud: "
        f"{100 * total_cloud / total_assignments:.2f}%"
    )

    return counts, segment_ids


# ---------------------------------------------------------
# Plot Assignment Distribution
# ---------------------------------------------------------
def plot_distribution(
    segment_counts,
    segment_ids,
    save_name,
    show=True,
):

    edge_pcts = []
    cloud_pcts = []

    segment_labels = [
        get_segment_name(segment_id)
        for segment_id in segment_ids
    ]

    for segment_id in segment_ids:

        edge = segment_counts[segment_id][0]
        cloud = segment_counts[segment_id][1]

        total = edge + cloud

        edge_pcts.append(100 * edge / total)
        cloud_pcts.append(100 * cloud / total)

    plt.rcParams.update({"font.size": 10})

    fig, ax = plt.subplots(figsize=(8, 4.5))

    x = np.arange(len(segment_labels))

    width = 0.35

    rects1 = ax.bar(
        x - width / 2,
        edge_pcts,
        width,
        label="Edge",
        color="#355C7D",
    )

    rects2 = ax.bar(
        x + width / 2,
        cloud_pcts,
        width,
        label="Cloudlet",
        color="#6C9BCF",
    )

    ax.set_ylabel("Percentage of assignments (%)")

    ax.set_title(
        "Assignment vector per model segment",
        fontweight="bold",
        pad=15,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        segment_labels,
        rotation=45,
        ha="right",
    )

    ax.set_ylim(0, 112)

    ax.set_yticks(np.arange(0, 101, 20))

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        framealpha=1.0,
        edgecolor="lightgray",
    )

    # Percentage labels
    for rects in (rects1, rects2):

        for rect in rects:

            height = rect.get_height()

            ax.annotate(
                f"{height:.1f}%",
                (
                    rect.get_x() + rect.get_width() / 2,
                    height,
                ),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        save_name,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"\nPlot saved as {save_name}")

    if show:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--graph",
        choices=["graph1", "graph2", "graph3"],
        default="graph1",
    )

    parser.add_argument(
        "--checkpoint_path",
        default=None,
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=NUM_EPISODES,
    )

    parser.add_argument(
        "--pipelines",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--environment",
        choices=["idle", "moving"],
        default="idle",
    )

    parser.add_argument(
        "--no_show",
        action="store_true",
    )

    args = parser.parse_args()

    if args.episodes < 1 or args.pipelines < 1:

        parser.error(
            "Episode and pipeline counts must be positive."
        )

    checkpoint = args.checkpoint_path or (
        f"unified_ppo_cot_{args.graph}_{args.environment}.pt"
    )

    trace = (
        IDLE_TRACE
        if args.environment == "idle"
        else MOVING_TRACE
    )

    counts, segment_ids = collect_assignments(
        graph=args.graph,
        checkpoint_path=checkpoint,
        num_episodes=args.episodes,
        total_pipelines=args.pipelines,
        contention_trace_path=trace,
    )

    save_name = (
        f"assignment_distribution_"
        f"{args.graph}_{args.environment}_"
        f"p{args.pipelines}_stochastic.png"
    )

    plot_distribution(
        counts,
        segment_ids,
        save_name,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
