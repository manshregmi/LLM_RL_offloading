import numpy as np
import pandas as pd
import random
from bisect import bisect_left
from typing import List, Tuple, Optional, Dict
from pathlib import Path
from dataclasses import dataclass
import csv
from datetime import datetime

from profiling.profiling_class import ProfilingData
from simulator.shortest_path_solver import (
    _evaluate_layer, build_flat_index, layer_compute_ms, run_dijkstra_partition,
)

# ==================== TRACE TRACKER ====================

class TraceTracker:
    def __init__(self, trace_data: List[Tuple[float, float, float]]):
        valid_data = []
        for t, bw, rtt in trace_data:
            if not pd.isna(bw) and not pd.isna(rtt):
                valid_data.append((float(t), float(bw), float(rtt)))
        if not valid_data:
            raise ValueError("No valid trace data provided")
        valid_data.sort(key=lambda x: x[0])

        self.timestamps = np.array([t for t, _, _ in valid_data], dtype=float)
        self.bandwidths = np.array([bw for _, bw, _ in valid_data], dtype=float)
        self.rtts = np.array([rtt for _, _, rtt in valid_data], dtype=float)

        self.min_timestamp = float(self.timestamps[0])
        self.normalized_timestamps = self.timestamps - self.min_timestamp
        self.total_duration = float(self.normalized_timestamps[-1])

        print(f"[OK] Loaded {len(self.timestamps)} trace samples")
        print(f"   Duration: {self.total_duration:.2f}s")
        print(f"   BW Range: {self.bandwidths.min():.1f}-{self.bandwidths.max():.1f} Mbps")
        print(f"   RTT Range: {self.rtts.min():.1f}-{self.rtts.max():.1f} ms")

    def _interpolate_value_at_time(self, time_seconds: float, values: np.ndarray) -> float:
        if self.total_duration > 0:
            query_time = time_seconds % self.total_duration
        else:
            query_time = time_seconds

        if query_time <= self.normalized_timestamps[0]:
            return float(values[0])
        if query_time >= self.normalized_timestamps[-1]:
            return float(values[-1])

        idx = bisect_left(self.normalized_timestamps, query_time)
        t0 = self.normalized_timestamps[idx - 1]
        t1 = self.normalized_timestamps[idx]
        v0 = values[idx - 1]
        v1 = values[idx]
        ratio = (query_time - t0) / (t1 - t0)
        return float(v0 + ratio * (v1 - v0))

    def get_bandwidth_at_time(self, time_seconds: float, use_normalized: bool = False) -> float:
        if use_normalized:
            query_time = float(time_seconds)
        else:
            query_time = float(time_seconds - self.min_timestamp)
        return max(1.0, self._interpolate_value_at_time(query_time, self.bandwidths))

    def get_rtt_at_time(self, time_seconds: float, use_normalized: bool = False) -> float:
        if use_normalized:
            query_time = float(time_seconds)
        else:
            query_time = float(time_seconds - self.min_timestamp)
        return max(0.0, self._interpolate_value_at_time(query_time, self.rtts))


# ==================== CSV LOADERS ====================

def load_trace_data_from_csv(csv_path: str) -> List[Tuple[float, float, float]]:
    df = pd.read_csv(csv_path)
    required = ['timestamp', 'bandwidth_mbps', 'rtt_ms']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"CSV missing required column: {col}")
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
    df['bandwidth_mbps'] = pd.to_numeric(df['bandwidth_mbps'], errors='coerce')
    df['rtt_ms'] = pd.to_numeric(df['rtt_ms'], errors='coerce')
    df = df.dropna(subset=required)
    return list(zip(df['timestamp'].astype(float).values,
                    df['bandwidth_mbps'].astype(float).values,
                    df['rtt_ms'].astype(float).values))


def load_contention_map_from_csv(csv_path: str) -> Dict[Tuple[int, int, int], Dict[str, float]]:
    df = pd.read_csv(csv_path)
    key_cols = ['n_llama', 'n_yolos', 'n_bart']
    for col in key_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype(int)

    cont_map = {}
    for _, row in df.iterrows():
        key = (int(row['n_llama']),
               int(row['n_yolos']),
               int(row['n_bart']))
        cont_map[key] = {
            'llama_extra': float(row['llama32_extra']),
            'yolos_extra': float(row['yolos_extra']),
            'bart_extra': float(row['bart_extra']),
        }
    print(f"[OK] Loaded {len(cont_map)} contention combinations")
    return cont_map


# ==================== THREAD STATE ====================

@dataclass
class ThreadState:
    thread_id: int
    assignment: List[int]          # flattened graph, 0=edge, 1=cloud
    current_layer: int             # -1 means between episodes
    cloud_pending_ms: float        # backlog from previous layers
    episode_count: int
    remaining_time: float          # seconds until current layer finishes
    time_offset: float             # per-thread time offset for trace queries
    total_latency_s: float = 0.0   # cumulative latency over all episodes (seconds)


# ==================== SIMULATOR ====================

class CloudEdgeSimulator:
    def __init__(
        self,
        profiling_data: ProfilingData,
        bandwidth_csv_path: Optional[str] = None,
        contention_csv_path: Optional[str] = None,
        seed: int = 42,
    ):
        self.profiling = profiling_data
        self.rng = random.Random(seed)
        self.flat_index = build_flat_index(profiling_data)
        self.layer_offsets = [0]
        for layer in profiling_data.layers:
            self.layer_offsets.append(self.layer_offsets[-1] + len(layer))
        self.total_nodes = self.layer_offsets[-1]

        self.trace_tracker = None
        if bandwidth_csv_path:
            try:
                trace_data = load_trace_data_from_csv(bandwidth_csv_path)
                if trace_data:
                    self.trace_tracker = TraceTracker(trace_data)
            except Exception as e:
                raise ValueError(f"Could not load trace data: {e}") from e
        self.fallback_bandwidth_mbps = 50.0
        self.fallback_rtt_ms = 10.0

        self.contention_map = None
        if contention_csv_path:
            try:
                self.contention_map = load_contention_map_from_csv(contention_csv_path)
            except Exception as e:
                raise ValueError(f"Could not load contention map: {e}") from e
        if self.contention_map is None:
            self.contention_map = {
                (0,0,0): {
                    'llama_extra': 0.0,
                    'yolos_extra': 0.0,
                    'bart_extra': 0.0
                }
            }

        self.i = 0
        self.j = 0
        self.k = 0
        self.cumulative_time_seconds = 0.0

        if self.trace_tracker:
            max_time = self.trace_tracker.total_duration
            self.episode_offset = self.rng.uniform(0, max_time * 0.9) if max_time > 0 else 0.0
        else:
            self.episode_offset = 0.0

        print(f"[CONFIG] Continuous system initialised. Trace offset: {self.episode_offset:.2f}s")

        self.tft_bw = None
        self.tft_rtt = None
        self.max_encoder_length = 32

    # ========== Helper: get bandwidth/rtt at a specific global time ==========
    def _get_bandwidth_at_global_time(self, global_time: float) -> float:
        if self.trace_tracker:
            query_time = float(global_time + self.episode_offset)
            return self.trace_tracker.get_bandwidth_at_time(query_time, use_normalized=True)
        return self.fallback_bandwidth_mbps

    def _get_rtt_at_global_time(self, global_time: float) -> float:
        if self.trace_tracker:
            query_time = float(global_time + self.episode_offset)
            return self.trace_tracker.get_rtt_at_time(query_time, use_normalized=True)
        return self.fallback_rtt_ms

    def get_current_bandwidth_mbps(self) -> float:
        return self._get_bandwidth_at_global_time(self.cumulative_time_seconds)
    

    def get_current_rtt_ms(self) -> float:
        return self._get_rtt_at_global_time(self.cumulative_time_seconds)

    def get_possible_actions(self, layer):
        if layer >= len(self.profiling.layers):
            return []
        nodes = self.profiling.get_num_nodes(layer)
        actions = []
        for pattern in range(2 ** nodes):
            a = np.zeros((nodes, 2), dtype=int)
            a[:, 0] = layer
            for i in range(nodes):
                a[i, 1] = (pattern >> i) & 1
            actions.append(a)
        return actions

    def _get_model_idx(self, layer, node):
        for start, end, segments, models in self.profiling.model_boundary_layers:
            if start <= layer <= end:
                if node >= len(models) or models[node] not in (0, 1, 2):
                    raise ValueError(f"Invalid model mapping for {(layer, node)}")
                return models[node]
        raise ValueError(f"No model mapping for {(layer, node)}")

    def _refresh_contention_from_threads(self, threads):
        raw = [0, 0, 0]
        for t in threads:
            if t.current_layer < 0:
                continue
            l = t.current_layer
            for n in range(len(self.profiling.layers[l])):
                if t.assignment[self.layer_offsets[l] + n] == 1:
                    raw[self._get_model_idx(l, n)] += 1
        self.raw_contention = tuple(raw)
        self.i, self.j, self.k = (min(v, 5) for v in raw)

    def _contention_row(self):
        key = (self.i, self.j, self.k)
        if key not in self.contention_map:
            raise ValueError(f"Missing contention profile {key}")
        return self.contention_map[key]

    def get_contention_extra_map(self):
        row = self._contention_row()
        extras = [row['llama_extra'], row['yolos_extra'], row['bart_extra']]
        return {(l, n): extras[self._get_model_idx(l, n)]
                for l, layer in enumerate(self.profiling.layers)
                for n in range(len(layer))}

    def get_next_state_cloud_waiting_time(self, layer, current_action, isAllCloud=False):
        # Compatibility: current layer's effective cloud time, not backlog.
        _, cloud_ms = layer_compute_ms(self.profiling, int(layer),
            tuple(int(x) for x in current_action[:, 1]), self.get_contention_extra_map())
        return cloud_ms

    def get_next_state(self, current_state, action, new_cloud_pending):
        _, _, layer, _ = current_state
        terminal = int(layer) + 1 >= len(self.profiling.layers)
        return (self.get_current_bandwidth_mbps(), new_cloud_pending,
                int(layer) if terminal else int(layer)+1,
                tuple(int(x) for x in action[:, 1])), terminal

    def compute_layer_duration(self, layer_idx, action_matrix, cloud_pending_ms,
                               prev_action_pattern, bandwidth, rtt_ms, contention_map,
                               *, assignment_prefix=None):
        """Compatibility wrapper around the solver's shared layer evaluator.

        bandwidth is Mbps. Full assignment_prefix is needed for skip edges.
        """
        if assignment_prefix is None:
            if layer_idx == 0:
                assignment_prefix = ()
            else:
                if prev_action_pattern is None:
                    raise ValueError("Previous assignment required")
                # For legacy callers, reject skip edges rather than invent locations.
                for node_id in self.profiling.layers[layer_idx]:
                    if any(p[0] != layer_idx - 1 for p in self.profiling.dependencies.get((layer_idx, node_id), [])):
                        raise ValueError("Full assignment_prefix required for skip dependencies")
                assignment_prefix = (0,) * self.layer_offsets[layer_idx-1] + tuple(prev_action_pattern)
        return _evaluate_layer(self.profiling, layer_idx,
            tuple(int(x) for x in action_matrix[:, 1]), tuple(assignment_prefix),
            self.flat_index, bandwidth, rtt_ms, contention_map, cloud_pending_ms)

    def compute_latency(self, current_state, current_action, cloud_pending_ms):
        # Legacy single-thread API: current cloud cost is recomputed consistently.
        bw, _, layer, prev = current_state
        layer = int(layer)
        if layer == 0:
            self._legacy_prefix = ()
        prefix = getattr(self, '_legacy_prefix', ())
        if len(prefix) != self.layer_offsets[layer]:
            raise ValueError("Legacy compute_latency requires sequential calls from layer 0")
        result, _ = self.compute_layer_duration(layer, current_action, 0.0,
            prev, bw, self.get_current_rtt_ms(), self.get_contention_extra_map(),
            assignment_prefix=prefix)
        self._legacy_prefix = prefix + tuple(int(x) for x in current_action[:, 1])
        self.cumulative_time_seconds += result
        return result

    def simulate_concurrent(self, num_threads=10, episodes_per_thread=10000,
                            use_tft=True, *, network_log_interval_s=1.0):
        """Full-length, no-EOS, closed-loop background pipelines.

        Dijkstra plans at episode start; execution uses current event snapshots.
        Preserve the original definition of contention (cloud-assigned nodes in
        current layers, including own node and transfer intervals; capped at 5).
        """
        if num_threads < 1 or episodes_per_thread < 1 or not self.profiling.layers:
            raise ValueError("Positive threads, episodes and a nonempty graph required")
        if network_log_interval_s <= 0:
            raise ValueError("network_log_interval_s must be positive")
        if use_tft and self.tft_bw is not None:
            raise NotImplementedError("TFT inference is not enabled in this generator")
        self.cumulative_time_seconds = 0.0
        self.i = self.j = self.k = 0
        self.raw_contention = (0, 0, 0)
        total_episodes = num_threads * episodes_per_thread
        completed = 0
        model_names = ('LLAMA', 'YOLOS', 'BART')
        # Statistics count actual executed nodes, not merely planned placements.
        counts = np.zeros((3, 2), dtype=np.int64)
        residence = np.zeros((3, 2), dtype=float)
        max_raw = [0, 0, 0]
        clipped_time = 0.0
        maximum_offset = self.trace_tracker.total_duration * 0.9 if self.trace_tracker else 10.0
        threads = [ThreadState(tid, [], -1, 0.0, 0, 0.0,
                              self.rng.uniform(0, maximum_offset)) for tid in range(num_threads)]
        def network(t):
            local_time = self.cumulative_time_seconds + t.time_offset
            return self._get_bandwidth_at_global_time(local_time), self._get_rtt_at_global_time(local_time)
        def plan(t, cmap):
            bw, rtt = network(t)
            t.assignment, _ = run_dijkstra_partition(self.profiling, bw, rtt, cmap)
            t.current_layer = 0
            t.cloud_pending_ms = 0.0
        def start_layer(t, cmap):
            l = t.current_layer
            start, end = self.layer_offsets[l:l+2]
            pattern = tuple(t.assignment[start:end])
            bw, rtt = network(t)
            duration, pending = _evaluate_layer(self.profiling, l, pattern,
                t.assignment[:start], self.flat_index, bw, rtt, cmap, 0.0)
            t.remaining_time = duration
            t.cloud_pending_ms = pending
            t.total_latency_s += duration
            for n, loc in enumerate(pattern):
                m = self._get_model_idx(l, n)
                counts[m, loc] += 1
                residence[m, loc] += duration
        # All new pipelines plan against the same initial background snapshot.
        cmap = self.get_contention_extra_map()
        for t in threads:
            plan(t, cmap)
        self._refresh_contention_from_threads(threads)
        cmap = self.get_contention_extra_map()
        for t in threads:
            start_layer(t, cmap)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'contention_log_{stamp}.csv'
        print(f'[START] {num_threads} threads, {episodes_per_thread} full-length episodes each; no EOS')
        print(f'[FILE] {filename}')
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp_s', 'bandwidth_mbps', 'rtt_ms', 'i', 'j', 'k',
                'llama_extra_ms', 'yolos_extra_ms', 'bart_extra_ms', 'episodes_completed', 'total_episodes'])
            def log():
                row = self._contention_row()
                writer.writerow([self.cumulative_time_seconds, self.get_current_bandwidth_mbps(),
                    self.get_current_rtt_ms(), self.i, self.j, self.k, row['llama_extra'],
                    row['yolos_extra'], row['bart_extra'], completed, total_episodes])
            log()
            next_log = network_log_interval_s
            last_progress = 0
            while completed < total_episodes:
                active = [t for t in threads if t.current_layer >= 0]
                if not active:
                    raise RuntimeError('Simulation stopped before all episodes completed')
                event_delta = min(t.remaining_time for t in active)
                # Log network at a regular cadence even if contention stays unchanged.
                dt = min(event_delta, max(0.0, next_log-self.cumulative_time_seconds))
                old_key = (self.i, self.j, self.k)
                for m, value in enumerate(self.raw_contention):
                    max_raw[m] = max(max_raw[m], value)
                if any(v > 5 for v in self.raw_contention):
                    clipped_time += dt
                self.cumulative_time_seconds += dt
                for t in active:
                    t.remaining_time = max(0.0, t.remaining_time-dt)
                # Batch simultaneous completions before computing new durations.
                finished = [t for t in active if t.remaining_time <= 1e-10]
                restarting = []
                advancing = []
                for t in finished:
                    if t.current_layer == len(self.profiling.layers)-1:
                        completed += 1
                        t.episode_count += 1
                        t.current_layer = -1
                        if t.episode_count < episodes_per_thread:
                            restarting.append(t)
                    else:
                        t.current_layer += 1
                        advancing.append(t)
                self._refresh_contention_from_threads(threads)
                if restarting:
                    cmap = self.get_contention_extra_map()
                    for t in restarting:
                        plan(t, cmap)
                self._refresh_contention_from_threads(threads)
                if finished:
                    cmap = self.get_contention_extra_map()
                    for t in advancing + restarting:
                        start_layer(t, cmap)
                periodic = self.cumulative_time_seconds >= next_log-1e-9
                if periodic:
                    next_log += network_log_interval_s
                if periodic or old_key != (self.i, self.j, self.k) or completed == total_episodes:
                    log()
                if completed//10 > last_progress//10:
                    last_progress = completed
                    print(f'[PROGRESS] T={self.cumulative_time_seconds:.2f}s | contention=({self.i},{self.j},{self.k}) | episodes={completed}/{total_episodes}', flush=True)
            f.flush()
        stats_file = f'contention_assignment_stats_{stamp}.csv'
        with open(stats_file, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['model', 'edge_nodes', 'cloud_nodes', 'cloud_pct', 'edge_layer_residence_s', 'cloud_layer_residence_s'])
            for m, name in enumerate(model_names):
                e, c = map(int, counts[m])
                pct = 100*c/(e+c) if e+c else 0.0
                w.writerow([name, e, c, pct, *residence[m]])
                print(f'[ASSIGNMENT] {name}: edge={e}, cloud={c}, cloud_pct={pct:.2f}%')
        print(f'[FINISH] {completed}/{total_episodes} episodes, makespan={self.cumulative_time_seconds:.3f}s')
        print(f'[STATS] Mean request latency: {1000*sum(t.total_latency_s for t in threads)/completed:.3f}ms')
        print(f'[STATS] Raw maximum tuple components: {tuple(max_raw)}; clipped time={clipped_time:.6f}s')
        print(f'[FILE] {filename}; {stats_file}')
        return filename
