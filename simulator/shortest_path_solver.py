"""
Whole-graph latency-optimal edge/cloud partition solver.

The public API is the same as the previous brute-force solver:
    evaluate_assignment(...)
    run_dijkstra_partition(...)

0 = Edge
1 = Cloud
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from profiling.profiling_class import ProfilingData


def layer_compute_ms(profiling, layer_idx, action_pattern, contention_map):
    """Return summed edge time and max contention-adjusted cloud time (ms).

    Contention map keys use the ordinal within a layer, as in the generator.
    Profiling getters use the actual node ID.
    """
    edge = []
    cloud = []
    for idx, node_id in enumerate(profiling.layers[layer_idx]):
        if action_pattern[idx] == 0:
            edge.append(float(profiling.get_node_edge_time(layer_idx, node_id)))
        else:
            cloud.append(float(profiling.get_node_cloud_time(layer_idx, node_id))
                         + float(contention_map.get((layer_idx, idx), 0.0)))
    if any(not np.isfinite(v) or v < 0 for v in edge + cloud):
        raise ValueError("Invalid computation latency")
    return sum(edge), max(cloud, default=0.0)


def _evaluate_layer(
    profiling, layer_idx, action_pattern, assignment_prefix, flat_index,
    bw, rtt, contention_map, cloud_pending_ms=0.0,
):
    """Shared barrier-per-layer cost; bw in Mbps, sizes in MB, RTT in ms.

    Preserve original destination-indexed transfer-size convention and max
    transfer/RTT floor. Cloud work completes in its own layer; no backlog.
    """
    if not np.isfinite(bw) or bw <= 0 or not np.isfinite(rtt) or rtt < 0:
        raise ValueError("Invalid bandwidth or RTT")
    if cloud_pending_ms != 0:
        raise ValueError("Nonzero pending is incompatible with layer barriers")
    layer = profiling.layers[layer_idx]
    if len(action_pattern) != len(layer) or any(a not in (0, 1) for a in action_pattern):
        raise ValueError("Invalid action pattern")
    bandwidth_MBps = bw / 8.0
    transfers = []
    def charge(size):
        size = float(size)
        if not np.isfinite(size) or size < 0:
            raise ValueError("Invalid transfer size")
        transfers.append(max(size / bandwidth_MBps, rtt / 1000.0))
    for idx, node_id in enumerate(layer):
        loc = action_pattern[idx]
        if layer_idx == 0:
            if loc == 1:
                charge(profiling.get_input_size())
        else:
            for parent in profiling.dependencies.get((layer_idx, node_id), []):
                parent_idx = flat_index[parent]
                if parent_idx >= len(assignment_prefix):
                    raise ValueError(f"Parent {parent} is not in an earlier layer")
                if assignment_prefix[parent_idx] != loc:
                    charge(profiling.get_output_size(layer_idx, node_id))
    edge_ms, cloud_ms = layer_compute_ms(profiling, layer_idx, action_pattern, contention_map)
    return max(transfers, default=0.0) + max(edge_ms, cloud_ms) / 1000.0, 0.0


def build_flat_index(profiling):
    return {(layer_idx, node_id): idx for idx, (layer_idx, node_id) in enumerate(
        (l, n) for l, layer in enumerate(profiling.layers) for n in layer
    )}


def evaluate_assignment(
    profiling: ProfilingData,
    bw: float,                      # Mbps
    rtt: float,                     # ms
    contention_map: Dict[Tuple[int, int], float],
    assignment: List[int],
) -> float:
    """Compute total latency for one complete whole-graph assignment."""

    total_nodes = sum(len(layer) for layer in profiling.layers)

    if len(assignment) != total_nodes:
        raise ValueError(f"Assignment length is {len(assignment)}, expected {total_nodes}")

    flat_index = {}
    flat_idx = 0

    for layer_idx, layer in enumerate(profiling.layers):
        for node_id in layer:
            flat_index[(layer_idx, node_id)] = flat_idx
            flat_idx += 1

    total_latency = 0.0
    cloud_pending_ms = 0.0
    flat_idx = 0

    for layer_idx, layer in enumerate(profiling.layers):
        num_nodes = len(layer)
        action_pattern = tuple(
            assignment[flat_idx + node_idx]
            for node_idx in range(num_nodes)
        )

        layer_latency, cloud_pending_ms = _evaluate_layer(
            profiling,
            layer_idx,
            action_pattern,
            tuple(assignment[:flat_idx]),
            flat_index,
            bw,
            rtt,
            contention_map,
            cloud_pending_ms,
        )

        total_latency += layer_latency
        flat_idx += num_nodes

    return total_latency


def run_dijkstra_partition(
    profiling_data: ProfilingData,
    bw_pred: float,
    rtt_pred: float,
    contention_extra_map: Dict[Tuple[int, int], float],
) -> Tuple[List[int], float]:
    """
    Find the globally minimum-latency assignment under a fixed snapshot.

    bw_pred is Mbps, rtt_pred is ms; no caller-side /8 conversion.

    This replaces exhaustive 2^N enumeration with dynamic programming.
    At each layer, every valid edge/cloud action is explored, but a state is
    removed when another state with the same future dependency information has
    both lower latency and lower cloud waiting time.
    """

    layers = profiling_data.layers

    if not layers:
        return [], 0.0

    if bw_pred <= 0:
        raise ValueError("Bandwidth must be greater than zero")

    # Flattened location of every graph node.
    flat_index = {}
    flat_idx = 0

    for layer_idx, layer in enumerate(layers):
        for node_id in layer:
            flat_index[(layer_idx, node_id)] = flat_idx
            flat_idx += 1

    # Remember a past node only until its final future dependency is processed.
    last_dependency_use = {}

    for (child_layer, _), parent_nodes in profiling_data.dependencies.items():
        for parent_layer, parent_node in parent_nodes:
            parent_key = (parent_layer, parent_node)
            last_dependency_use[parent_key] = max(
                child_layer,
                last_dependency_use.get(parent_key, -1),
            )

    # State: (total_latency_s, cloud_pending_ms, flattened_assignment)
    states = [(0.0, 0.0, ())]

    for layer_idx, layer in enumerate(layers):
        num_nodes = len(layer)

        # Same rule as CloudEdgeSimulator: final layer executes on Edge.
        if layer_idx == len(layers) - 1:
            possible_actions = [tuple(0 for _ in range(num_nodes))]
        else:
            possible_actions = [
                tuple(
                    (mask >> node_idx) & 1
                    for node_idx in range(num_nodes)
                )
                for mask in range(1 << num_nodes)
            ]

        # Past assignments that can still affect a future transmission.
        active_dependencies = sorted(
            node_key
            for node_key, last_use in last_dependency_use.items()
            if node_key[0] <= layer_idx and last_use > layer_idx
        )

        # dependency_signature -> Pareto-optimal states
        next_states = {}

        for total_latency, cloud_pending_ms, assignment in states:
            for action_pattern in possible_actions:
                layer_latency, new_cloud_pending_ms = _evaluate_layer(
                    profiling_data,
                    layer_idx,
                    action_pattern,
                    assignment,
                    flat_index,
                    bw_pred,
                    rtt_pred,
                    contention_extra_map,
                    cloud_pending_ms,
                )

                new_assignment = assignment + action_pattern
                new_total_latency = total_latency + layer_latency

                dependency_signature = tuple(
                    new_assignment[flat_index[node_key]]
                    for node_key in active_dependencies
                )

                candidate = (
                    new_total_latency,
                    new_cloud_pending_ms,
                    new_assignment,
                )

                frontier = next_states.setdefault(dependency_signature, [])

                # Existing state dominates this candidate.
                if any(
                    old_latency <= new_total_latency
                    and old_pending <= new_cloud_pending_ms
                    for old_latency, old_pending, _ in frontier
                ):
                    continue

                # Remove states dominated by this candidate.
                frontier[:] = [
                    old_state
                    for old_state in frontier
                    if not (
                        new_total_latency <= old_state[0]
                        and new_cloud_pending_ms <= old_state[1]
                    )
                ]

                frontier.append(candidate)

        states = [
            state
            for frontier in next_states.values()
            for state in frontier
        ]

        if not states:
            raise RuntimeError(
                f"No valid partition state remained after layer {layer_idx}"
            )

    best_latency, _, best_assignment = min(
        states,
        key=lambda state: state[0],
    )

    return list(best_assignment), best_latency