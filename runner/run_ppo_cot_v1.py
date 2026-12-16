"""
Runner for UnifiedPPOCOT.

Signature mirrors train_a2c_agent so main_ppo_cot.py can swap it in
one-for-one. Replaces the two-agent A2C pipeline (TabularActorCriticAgent
+ GroupingRL) with a single PPO that makes both decisions.
"""

import os
import time
import numpy as np

from profiling.profiling_class import ProfilingData
from simulator.simulator import CloudEdgeSimulator
from models.unified_ppo_cot_v1 import UnifiedPPOCOT
from plot_training_assignment import AssignmentRecorder, plot_history


# ------------------------------------------------------------------ helpers

IDLE_TRACE = os.path.join(
    "simulator", "data", "contention_log_20261215_131510.csv"
)

MOVING_TRACE = os.path.join(
    "simulator", "data", "contention_log_20260811_103925.csv"
)


def configure_simulator(
    simulator,
    contention_trace_path=None,
    checkpoint_path=None,
    environment=None,
):
    """
    Load the contention trace and dynamically determine
    the checkpoint filename based on graph and environment.
    """

    graph = simulator.profiling.graph_index

    # Select default contention trace
    if contention_trace_path is None:
        contention_trace_path = IDLE_TRACE

    # Load the selected contention trace
    simulator.load_contention_trace(contention_trace_path)

    # Determine whether the selected trace is idle or moving
    idle = (
        os.path.basename(contention_trace_path)
        == os.path.basename(IDLE_TRACE)
    )

    if environment is None:
        environment = "idle" if idle else "moving"

    # Generate checkpoint filename if not explicitly provided
    if checkpoint_path is None:
        checkpoint_path = (
            f"unified_ppo_cot_{graph}_{environment}.pt"
        )

    return checkpoint_path, contention_trace_path, environment


def create_initial_state(simulator):
    """
    Initialize each episode using actual trace bandwidth.
    Previous cloudlet execution cost is zero because no
    action has been executed yet.
    """

    simulator.reset_layer_count()
    simulator.reset_episode_time()

    # Obtain actual environmental conditions
    i, j, k, bandwidth_mbps = simulator.get_contention_at_time(
        simulator.cumulative_time_seconds
        + simulator.episode_offset
    )

    # Convert Mbps to MB/s
    bandwidth = float(bandwidth_mbps) / 8.0

    cloud_contention = 0.0
    previous_assignment = None

    segment = simulator.get_segment_tuple(0)

    return (
        bandwidth,
        cloud_contention,
        segment,
        previous_assignment,
    )


def _respect_simulator_action_constraints(simulator, action_matrix):
    """Use the simulator's unique legal action when a layer is constrained."""
    possible_actions = simulator.get_possible_actions()
    if not possible_actions:
        raise RuntimeError("No legal action for the current layer")
    if len(possible_actions) == 1:
        return possible_actions[0].copy()
    return action_matrix


def _execute_episode(
    agent: UnifiedPPOCOT,
    simulator,
    initial_state,
    assignment_callback=None,
) -> float:
    """Run one full episode. Returns total_latency_s."""

    plan = agent.start_episode(initial_state)
    total_latency_s = 0.0

    # ---------- Whole-graph shortcut ----------

    if plan.mode in ("whole_edge", "whole_cloud"):

        state, done = initial_state, False

        while not done:

            layer = simulator.get_current_layer_index()
            n = simulator.profiling.get_num_nodes(layer)

            action_matrix = np.zeros((n, 2), dtype=int)
            action_matrix[:, 0] = layer
            action_matrix[:, 1] = plan.whole_action
            # Apply the simulator constraint before logging, latency and state update.
            action_matrix = _respect_simulator_action_constraints(simulator, action_matrix)
            if assignment_callback is not None:
                assignment_callback(layer, action_matrix.copy())

            next_layer = min(
                layer + 1,
                len(simulator.profiling.layers) - 1,
            )

            cloud_pending, bw = (
                simulator.get_next_state_cloud_waiting_time(
                    next_layer,
                    action_matrix,
                    isAllCloud=(plan.whole_action == 1),
                )
            )

            lat = simulator.compute_latency(
                state,
                action_matrix,
                cloud_pending,
            )

            total_latency_s += lat

            state, done = simulator.get_next_state(
                state,
                action_matrix,
                cloud_pending,
                bw,
            )

        agent.finish_episode(total_latency_s)

        return total_latency_s

    # ---------- Partitioned path ----------

    layer_to_group = {}

    for g_id, subgroups in enumerate(plan.groups):
        for sg in subgroups:
            for (l, _n) in sg:
                layer_to_group[l] = g_id

    state, done = initial_state, False

    current_group = -1

    group_actions: dict = {}
    group_decisions: dict = {}
    subgroup_latency: dict = {}

    while not done:

        layer = simulator.get_current_layer_index()
        g_id = layer_to_group.get(layer, -1)

        # Generate subgroup actions when entering a new group
        if g_id >= 0 and g_id != current_group:

            current_group = g_id

            g_start, g_end = plan.group_layer_ranges[g_id]

            n_sg = len(plan.groups[g_id])

            for s_id, _sg_nodes in enumerate(plan.groups[g_id]):

                final, decisions = agent.choose_subgroup_action(
                    state,
                    g_id=g_id,
                    n_groups=len(plan.groups),
                    s_id=s_id,
                    n_subgroups=n_sg,
                    group_start=g_start,
                    group_end=g_end,
                    layer=layer,
                )

                group_actions[(g_id, s_id)] = final
                group_decisions[(g_id, s_id)] = decisions

        # Construct action matrix for the current layer
        n = simulator.profiling.get_num_nodes(layer)

        action_matrix = np.zeros((n, 2), dtype=int)
        action_matrix[:, 0] = layer

        for node_idx in range(n):

            for (gg, ss), final in group_actions.items():

                if gg != g_id:
                    continue

                if (layer, node_idx) in plan.groups[gg][ss]:

                    action_matrix[node_idx, 1] = final

                    break

        # Record committed assignments for the partitioned path
        # Apply the simulator constraint before logging, latency and state update.
        action_matrix = _respect_simulator_action_constraints(simulator, action_matrix)
        if assignment_callback is not None:
            assignment_callback(layer, action_matrix.copy())

        # Obtain next-state bandwidth and cloud contention
        next_layer = min(
            layer + 1,
            len(simulator.profiling.layers) - 1,
        )

        cloud_pending, bw = (
            simulator.get_next_state_cloud_waiting_time(
                next_layer,
                action_matrix,
            )
        )

        # Compute current-layer latency
        lat = simulator.compute_latency(
            state,
            action_matrix,
            cloud_pending,
        )

        total_latency_s += lat

        # Identify subgroups present in the current layer
        present = [
            (gg, ss)
            for (gg, ss) in group_actions
            if gg == g_id
            and any(
                l == layer
                for (l, _) in plan.groups[gg][ss]
            )
        ]

        # Distribute layer latency among participating subgroups
        if present:

            share = lat / len(present)

            for key in present:

                subgroup_latency[key] = (
                    subgroup_latency.get(key, 0.0) + share
                )

        # Transition to the next state
        state, done = simulator.get_next_state(
            state,
            action_matrix,
            cloud_pending,
            bw,
        )

    # Record accumulated subgroup latencies
    for key, lat in subgroup_latency.items():

        agent.record_subgroup_latency(
            lat,
            group_decisions[key],
        )

    # Record episode-level latency
    agent.finish_episode(total_latency_s)

    return total_latency_s


# ------------------------------------------------------------------ training

def train_ppo_cot(
    profiling_data: ProfilingData,
    episodes: int = 50000,
    is_test: bool = False,
    verbose: bool = True,
    total_pipelines: int = 1,
    batch_episodes: int = 8,
    checkpoint_path: str = None,
    print_interval: int = 10,
    contention_trace_path: str = None,
    record_assignments: bool = True,
    resume: bool = True,
    environment: str = None,
):
    """
    Mirrors run_a2c.train_a2c_agent's signature + return shape:

    (
        agent,
        episode_latencies_ms,
        episode_groups,
        episode_overhead_s
    )
    """

    # Initialize simulator
    simulator = CloudEdgeSimulator(
        profiling_data,
        total_pipeline=total_pipelines,
    )

    # Configure contention trace and dynamic checkpoint path
    checkpoint_path, contention_trace_path, environment = (
        configure_simulator(
            simulator=simulator,
            contention_trace_path=contention_trace_path,
            checkpoint_path=checkpoint_path,
            environment=environment,
        )
    )

    # Initialize unified PPO agent
    agent = UnifiedPPOCOT(
        profiling=profiling_data,
        simulator=simulator,
        total_pipelines=total_pipelines,
    )

    # Preserve existing resume behavior unless explicitly disabled.
    if resume:
        agent.load(checkpoint_path)
    elif os.path.exists(checkpoint_path):
        raise FileExistsError(f"Fresh training requires a new checkpoint path: {checkpoint_path}")
    if not is_test:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)

    if verbose:

        print("=" * 80)
        print("TRAINING: Unified PPO-COT")
        print("=" * 80)

        print(f"Graph:             {profiling_data.graph_index}")
        print(f"Environment:       {environment}")
        print(f"Contention trace:  {contention_trace_path}")
        print(f"Checkpoint path:   {checkpoint_path}")
        print(f"Layers:            {agent.n_layers}")
        print(f"Pipelines:         {total_pipelines}")
        print(f"Episodes:          {episodes}")
        print(f"Batch episodes:    {batch_episodes}")
        print(f"Feature dim:       {agent.feature_dim}")
        print(f"K choices (n_k):   {agent.n_k}")

        print(
            f"K min / max:       "
            f"{agent.k_choices[0]} / {agent.k_choices[-1]}"
        )

        print(f"Max subgroup size: {agent.max_subgroup_size}")

        print("=" * 80)

    episode_latencies_ms = []
    episode_groups = []
    episode_overhead_s = []
    episode_tokens = []

    # Passive logging: one row per episode, one column per graph node.
    assignment_recorder = None
    if record_assignments and not is_test:
        assignment_recorder = AssignmentRecorder(simulator.profiling, episodes)
        checkpoint_stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
        assignment_prefix = os.path.join(
            "results", "training_assignments",
            f"{profiling_data.graph_index}_{environment}_p{total_pipelines}_ep{episodes}",
            checkpoint_stem,
        )

    # ---------- Training loop ----------

    for episode in range(episodes):

        if assignment_recorder is not None:
            assignment_recorder.begin_episode()

        initial_state = create_initial_state(simulator)

        t0 = time.time()

        total_latency_s = _execute_episode(
            agent,
            simulator,
            initial_state,
            assignment_callback=(
                assignment_recorder.record if assignment_recorder is not None else None
            ),
        )

        overhead_s = time.time() - t0

        if assignment_recorder is not None:
            assignment_recorder.end_episode()

        total_tokens = simulator.get_total_generated_tokens(True)

        # Store episode statistics
        episode_latencies_ms.append(total_latency_s * 1000.0)
        episode_tokens.append(total_tokens)
        episode_overhead_s.append(overhead_s)

        plan = agent.last_episode_plan

        episode_groups.append(
            plan.k if plan.mode == "partitioned" else 1
        )

        # Update PPO policy
        if not is_test and (episode + 1) % batch_episodes == 0:

            agent.update()

        # Print training progress
        if verbose and episode % print_interval == 0:

            avg_lat = np.mean(
                episode_latencies_ms[-print_interval:]
            )

            print(
                f"Episode {episode:5d} | "
                f"Latency: {total_latency_s * 1000:8.1f} ms | "
                f"Avg: {avg_lat:8.1f} ms | "
                f"Best: {agent.best_episode_latency_ms:8.1f} ms | "
                f"Mode: {plan.mode:12s} | "
                f"K: {plan.k:4d}"
            )

        # Save checkpoint every 500 episodes
        if not is_test and (episode + 1) % 500 == 0:

            agent.save(checkpoint_path)

    # Save final checkpoint
    if not is_test:

        agent.save(checkpoint_path)

    # Save the complete history before plotting. No policy inference is performed.
    if assignment_recorder is not None:
        history_path, segments_path = assignment_recorder.save(assignment_prefix)
        plot_history(history_path, segments_path,
                     output_path=f"{assignment_prefix}_distribution.png", show=False)

    # ---------- Training summary ----------

    if verbose:

        print("=" * 80)
        print("TRAINING COMPLETE")
        print("=" * 80)

        print(f"Graph: {profiling_data.graph_index}")
        print(f"Environment: {environment}")
        print(f"Checkpoint path: {checkpoint_path}")

        print(
            f"Best latency: "
            f"{agent.best_episode_latency_ms:.2f} ms"
        )

        print(
            f"Mean latency (last 100): "
            f"{np.mean(episode_latencies_ms[-100:]):.2f} ms"
        )

        print(
            f"Mean groups per episode: "
            f"{np.mean(episode_groups):.2f}"
        )

        print(
            f"Mean overhead per episode: "
            f"{np.mean(episode_overhead_s) * 1000:.2f} ms"
        )

        if episode_tokens and np.mean(episode_tokens[-100:]) > 0:

            print(
                f"Mean time/token (last 100): "
                f"{np.mean(episode_latencies_ms[-100:]) / max(np.mean(episode_tokens[-100:]), 1e-9):.4f} ms"
            )

        print("=" * 80)

    return (
        agent,
        episode_latencies_ms,
        episode_groups,
        episode_overhead_s,
    )


# ------------------------------------------------------------------ evaluate

def evaluate_ppo_cot(
    profiling_data: ProfilingData,
    checkpoint_path: str = None,
    num_episodes: int = 100,
    total_pipelines: int = 1,
    contention_trace_path: str = None,
    assignment_callback=None,
    stochastic=False,
):
    """
    Evaluate the trained policy with greedy or stochastic action selection.

    Returns:
        (latencies_ms, groups_per_ep)
    """

    # Initialize simulator
    simulator = CloudEdgeSimulator(
        profiling_data,
        total_pipeline=total_pipelines,
    )

    # Configure contention trace and dynamic checkpoint path
    checkpoint_path, contention_trace_path, environment = (
        configure_simulator(
            simulator=simulator,
            contention_trace_path=contention_trace_path,
            checkpoint_path=checkpoint_path,
        )
    )

    # Initialize unified PPO agent
    agent = UnifiedPPOCOT(
        profiling=profiling_data,
        simulator=simulator,
        total_pipelines=total_pipelines,
    )

    print("=" * 80)
    print("EVALUATING: Unified PPO-COT")
    print("=" * 80)
    print(f"Graph:             {profiling_data.graph_index}")
    print(f"Environment:       {environment}")
    print(f"Contention trace:  {contention_trace_path}")
    print(f"Checkpoint path:   {checkpoint_path}")
    print(f"Episodes:          {num_episodes}")
    print("=" * 80)

    # Load the corresponding trained checkpoint
    if not agent.load(checkpoint_path):
        raise RuntimeError(f"Failed to load checkpoint: {checkpoint_path}")

    # Select actions without updating model weights.
    agent.set_eval_mode(not stochastic)
    agent.net.eval()
    print(f"Action selection: {'stochastic' if stochastic else 'greedy'}")

    latencies_ms = []
    groups = []

    # ---------- Evaluation loop ----------

    for _ in range(num_episodes):

        state = create_initial_state(simulator)

        lat_s = _execute_episode(
            agent,
            simulator,
            state,
            assignment_callback=assignment_callback,
        )

        # Discard rollout experiences accumulated during stochastic evaluation.
        if stochastic:
            agent.buffer.clear()

        latencies_ms.append(lat_s * 1000.0)

        plan = agent.last_episode_plan

        groups.append(
            plan.k if plan.mode == "partitioned" else 1
        )

    return latencies_ms, groups