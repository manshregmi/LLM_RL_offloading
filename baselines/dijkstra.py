"""Exact time-dependent shortest path for the complete profiled DFG.

No EOS samples during search. The simulator executes the resulting fixed plan.
Default: sample-and-hold BW and contention at frame-relative 1 s boundaries.
Use native sampling and runner bandwidth semantics for comparisons with old runs.
"""
from copy import copy
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count, product
from math import floor, isfinite, nextafter, inf, isclose
from pathlib import Path
from time import perf_counter
import csv
import random
import numpy as np
from simulator.simulator import CloudEdgeSimulator
from plot_training_assignment import AssignmentRecorder
def action_matrix(layer, pattern):
    a = np.empty((len(pattern), 2), dtype=int)
    a[:, 0] = layer
    a[:, 1] = pattern
    return a



def plot_distribution(history_path, segments_path, output_path, policy, show=False):
    """Use the same counts and style as PPO; label this as a baseline, not training."""
    import matplotlib.pyplot as plt
    from plot_training_assignment import segment_labels
    history = np.load(history_path, allow_pickle=False)
    segments = np.load(segments_path, allow_pickle=False)
    ids, labels = segment_labels(segments)
    edge_pct, cloud_pct = [], []
    print(f'\nAssignment matrix: {history.shape}')
    print(f'Unrecorded node slots (excluded): {np.count_nonzero(history == -1)}')
    print('Assignment distribution across all recorded requests:')
    for sid, name in zip(ids, labels):
        values = history[:, segments == sid]
        e, c = int(np.count_nonzero(values == 0)), int(np.count_nonzero(values == 1))
        n = e + c
        ep, cp = (100 * e / n, 100 * c / n) if n else (float('nan'), float('nan'))
        edge_pct.append(ep)
        cloud_pct.append(cp)
        print(f'{name:10s}: edge={e}, cloud={c}, edge={ep:.1f}%, cloud={cp:.1f}%')
    e, c = np.count_nonzero(history == 0), np.count_nonzero(history == 1)
    if e + c:
        print(f'Overall: edge={100*e/(e+c):.2f}%, cloud={100*c/(e+c):.2f}%')
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for shift, vals, name, color in [(-.175, edge_pct, 'Edge', '#355C7D'),
                                     (.175, cloud_pct, 'Cloudlet', '#6C9BCF')]:
        bars = ax.bar(x + shift, vals, .35, label=name, color=color)
        ax.bar_label(bars, labels=[f'{v:.1f}%' if np.isfinite(v) else 'N/A' for v in vals],
                     padding=3, fontsize=9)
    title = 'Dynamic Dijkstra' if policy == 'dijkstra' else policy.replace('_', ' ').title()
    ax.set_title(f'{title}: assignment distribution ({len(history):,} requests)', fontweight='bold', pad=15)
    ax.set_ylabel('Percentage of assignments (%)')
    ax.set_xticks(x, labels, rotation=45, ha='right')
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=2, edgecolor='lightgray')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    print(f'Plot saved as {output_path}')





class SearchLimitExceeded(RuntimeError):
    pass


@dataclass
class ExactPlan:
    assignments: dict
    start_times: dict
    latency_s: float
    expanded: int
    boundaries: list


class TimeDependentDijkstra:
    def __init__(self, profiling, interval=1.0, sampling='interval',
                 bandwidth_mode='trace', max_expansions=2000000, pure_dijkstra=False):
        self.profiling = profiling
        self.n_layers = len(profiling.layers)
        self.patterns = [tuple(product((0, 1), repeat=profiling.get_num_nodes(l)))
                         for l in range(self.n_layers)]
        self.matrices = [{p: action_matrix(l, p) for p in self.patterns[l]}
                         for l in range(self.n_layers)]
        self.segments = []
        for l in range(self.n_layers):
            matches = [b for b in profiling.model_boundary_layers if b[0] <= l <= b[1]]
            if len(matches) != 1:
                raise ValueError(f'Layer {l}: expected exactly one segment boundary')
            self.segments.append(tuple(map(int, matches[0][2])))

        if not isfinite(interval) or interval <= 0 or max_expansions < 0:
            raise ValueError('interval must be positive; max_expansions must be nonnegative')
        if sampling not in ('interval', 'native') or bandwidth_mode not in ('trace', 'runner'):
            raise ValueError('Invalid sampling or bandwidth mode')
        self.interval = interval
        self.sampling = sampling
        self.bandwidth_mode = bandwidth_mode
        self.max_expansions = max_expansions
        self.pure_dijkstra = pure_dijkstra

    def sample(self, sim, elapsed):
        t = elapsed if self.sampling == 'native' else floor(elapsed / self.interval) * self.interval
        i, j, k, bw = sim.get_contention_at_time(sim.episode_offset + t)
        bw = float(bw)
        if not isfinite(bw) or bw <= 0:
            raise ValueError(f'Invalid bandwidth {bw} Mbps at t={t}')
        return int(i), int(j), int(k), bw

    def _cost(self, scratch, layer, prev, parent, pattern, bw, sample):
        scratch.layer_index = layer
        scratch.cumulative_time_seconds = 0.0
        scratch.previous_parent_node_assignment = parent
        scratch.get_contention_at_time = lambda _: sample
        action = self.matrices[layer][pattern]
        pending, next_bw = scratch.get_next_state_cloud_waiting_time(
            min(layer+1, self.n_layers-1), action, isAllCloud=False)
        latency = float(scratch.compute_latency((bw, 0.0, self.segments[layer], prev), action, pending))
        if not isfinite(latency) or latency < 0:
            raise ValueError(f'Invalid transition latency at layer {layer}: {latency}')
        remembered = scratch.previous_parent_node_assignment
        return latency, None if remembered is None else int(remembered), float(next_bw)

    def _lower_bounds(self, sim, initial_bw):
        """Reverse shortest path in a relaxed graph: best BW and best per-model
        contention independently, ignoring timing. Every edge is no more costly
        than its counterpart in the time-dependent graph (full DFG, EOS false).
        """
        scratch = copy(sim)
        scratch.isEos1 = scratch.isEos2 = False
        # Include zero for the simulator's missing-key fallback. Taking minima
        # over the entire map is conservative even for keys never in the trace.
        fields = ('llama_extra', 'yolos_extra', 'bart_extra')
        optimistic = {f: min([0.0] + [float(r[f]) for r in sim.contention_map.values()]) for f in fields}
        bw = max(float(initial_bw), float(sim.contention_trace['bandwidth_mbps'].max()) / 8.0)
        if not isfinite(bw) or bw <= 0 or not all(isfinite(v) for v in optimistic.values()):
            raise ValueError('Invalid optimistic bandwidth/contention bounds')
        scratch.contention_map = {(0,0,0): optimistic}
        sample = (0,0,0,bw*8.0)
        h = {}
        for layer in range(self.n_layers-1, -1, -1):
            prevs = (None,) if layer == 0 else self.patterns[layer-1]
            for prev in prevs:
                for parent in (None,0,1):
                    best = inf
                    for pattern in self.patterns[layer]:
                        c, p, _ = self._cost(scratch, layer, prev, parent, pattern, bw, sample)
                        tail = 0.0 if layer+1 == self.n_layers else h[layer+1,pattern,p]
                        best = min(best, nextafter(c+tail, -inf))
                    h[layer,prev,parent] = max(0.0,best)
        return h

    def solve_frame(self, sim, initial_bw):
        """Exact label search; no time rounding, beam, or arrival dominance.
        A* priority is equivalent to using an admissible shortest-path potential;
        --pure_dijkstra uses elapsed time only. First popped goal is optimal.
        """
        initial_bw = float(initial_bw)
        if not isfinite(initial_bw) or initial_bw <= 0:
            raise ValueError('Invalid initial bandwidth')
        scratch = copy(sim)
        # Full profiled graph, no future EOS assumptions or draws.
        scratch.isEos1 = scratch.isEos2 = False
        parent = sim.previous_parent_node_assignment
        parent = None if parent is None else int(parent)
        # Complete future-relevant state; exact float arrival time, not a bucket.
        source = (0, None, parent, 0.0, initial_bw)
        h = {} if self.pure_dijkstra else self._lower_bounds(sim, initial_bw)
        def priority(v):
            layer, prev, remembered, elapsed, _ = v
            bound = h.get((layer,prev,remembered),0.0)
            # Conservative allowance for float accumulation in the simulator.
            return max(elapsed, elapsed + bound - 1e-10*(1+elapsed+bound)*self.n_layers)
        serial = count()
        queue = [(priority(source), next(serial), source)]
        predecessor = {source: None}
        expanded = 0
        samples = {}
        while queue:
            _, _, vertex = heappop(queue)
            layer, prev, remembered, elapsed, incoming_bw = vertex
            if layer == self.n_layers:
                path, times = {}, {}
                goal = vertex
                while vertex != source:
                    old, pattern = predecessor[vertex]
                    path[old[0]], times[old[0]] = pattern, old[3]
                    vertex = old
                path, times = dict(sorted(path.items())), dict(sorted(times.items()))
                boundaries = []
                last_bucket = None
                for l,t in times.items():
                    bucket = floor(t/self.interval)
                    if bucket != last_bucket:
                        boundaries.append((bucket,l,t,self.sample(sim,t)))
                        last_bucket = bucket
                return ExactPlan(path,times,goal[3],expanded,boundaries)
            if self.max_expansions and expanded >= self.max_expansions:
                raise SearchLimitExceeded(f'Exact search exceeded {self.max_expansions:,} expanded states; no certified result. Increase --max_expansions or try a smaller graph.')
            expanded += 1
            key = elapsed if self.sampling == 'native' else floor(elapsed/self.interval)
            if key not in samples:
                samples[key] = self.sample(sim,elapsed)
            sample = samples[key]
            bw = sample[3]/8.0 if self.bandwidth_mode == 'trace' else incoming_bw
            for pattern in self.patterns[layer]:
                lat, new_parent, next_bw = self._cost(scratch,layer,prev,remembered,pattern,bw,sample)
                # Identical complete states may safely merge; different arrival
                # times NEVER merge even if they belong to the same interval.
                successor = (layer+1, pattern, new_parent, elapsed+lat,
                             next_bw if self.bandwidth_mode == 'runner' else 0.0)
                if successor in predecessor:
                    continue
                predecessor[successor] = (vertex,pattern)
                heappush(queue,(priority(successor),next(serial),successor))
        raise RuntimeError('No complete feasible path')


def execute_frame(sim, solver, plan, state, recorder):
    """Execute fixed full-DFG assignments. Only the original simulator draws EOS.
    Sampling convention is identical to planning; no replanning after jumps.
    """
    original_lookup = sim.get_contention_at_time
    def held_lookup(query):
        if solver.sampling == 'native':
            return original_lookup(query)
        # Simulator calls with current elapsed + offset; use the live elapsed
        # directly to avoid cancellation near exact interval boundaries.
        elapsed = sim.cumulative_time_seconds
        return original_lookup(sim.episode_offset + floor(elapsed/solver.interval)*solver.interval)
    sim.get_contention_at_time = held_lookup
    latency = 0.0
    steps = 0
    done = False
    try:
        while not done:
            layer = int(sim.get_current_layer_index())
            a = solver.matrices[layer][plan.assignments[layer]]
            recorder.record(layer,a)
            pending,bw = sim.get_next_state_cloud_waiting_time(min(layer+1,solver.n_layers-1),a,isAllCloud=False)
            if solver.bandwidth_mode == 'trace':
                state = (bw,state[1],state[2],state[3])
            lat = float(sim.compute_latency(state,a,pending))
            if not isfinite(lat) or lat < 0:
                raise ValueError(f'Invalid realized latency: {lat}')
            latency += lat
            state,done = sim.get_next_state(state,a,pending,bw)
            steps += 1
            if steps > solver.n_layers:
                raise RuntimeError('Unexpected repeated/backward execution')
    finally:
        # Remove instance override; restore original method semantics.
        del sim.get_contention_at_time
    return latency,sim.get_total_generated_tokens(True),state,steps


def run_baseline(profiling, contention_trace_path, episodes=10000, total_pipelines=1, interval_s=1.0,
                 sampling='interval', bandwidth_mode='trace', seed=42,
                 max_expansions=2000000, pure_dijkstra=False, output_prefix='results/td_dijkstra/run',
                 print_interval=1, debug=False, show=False):
    interval = interval_s
    if min(episodes,total_pipelines,print_interval)<1:
        raise ValueError('Positive episode, pipeline and print values required')
    random.seed(seed); np.random.seed(seed)
    sim = CloudEdgeSimulator(profiling,total_pipeline=total_pipelines)
    sim.load_contention_trace(str(contention_trace_path))
    solver = TimeDependentDijkstra(sim.profiling,interval,sampling,bandwidth_mode,max_expansions,pure_dijkstra)
    recorder = AssignmentRecorder(sim.profiling,episodes)
    full_recorder = AssignmentRecorder(sim.profiling,episodes)
    prefix=Path(output_prefix); prefix.parent.mkdir(parents=True,exist_ok=True)
    csv_path=Path(str(prefix)+'_episodes.csv')
    rows=[]; previous=None
    print(f'TD-Dijkstra | graph={profiling.graph_index} | sampling={sampling} | interval={interval}s | bandwidth={bandwidth_mode}')
    print('Exact full-profile search; fixed assignment replay with simulator EOS; no beam/time rounding.')
    try:
        for ep in range(episodes):
            sim.reset_layer_count(); sim.reset_episode_time()
            # Same incoming bandwidth convention as PPO if explicitly requested.
            sample=solver.sample(sim,0.0)
            bw = sample[3]/8.0 if bandwidth_mode=='trace' else (12.0 if previous is None else previous[0])
            cont = 0.0 if previous is None else previous[1]
            state=(bw,cont,sim.get_segment_tuple(0),None)
            t=perf_counter(); plan=solver.solve_frame(sim,bw); solve_ms=(perf_counter()-t)*1000
            full_recorder.begin_episode()
            for layer,pattern in plan.assignments.items():
                full_recorder.record(layer,solver.matrices[layer][pattern])
            full_recorder.end_episode()
            if debug and ep<3:
                for bucket,layer,elapsed,s in plan.boundaries:
                    print(f'  INTERVAL {bucket} | source layer={layer} | t={elapsed:.6f}s | BW={s[3]/8:.4f} MB/s | load={s[:3]}')
            recorder.begin_episode()
            latency,tokens,previous,steps=execute_frame(sim,solver,plan,state,recorder)
            recorder.end_episode()
            row=dict(episode=ep+1,latency_ms=latency*1000,generated_tokens=int(tokens),
                     full_profile_optimal_ms=plan.latency_s*1000,optimization_ms=solve_ms,
                     expanded_states=plan.expanded,executed_layers=steps,intervals=len(plan.boundaries),
                     trace_offset_s=sim.episode_offset,initial_bw_MBps=bw,certified_full_profile=True)
            rows.append(row)
            with csv_path.open('a' if ep else 'w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                if not ep: writer.writeheader()
                writer.writerow(row)
            if ep==0 or (ep+1)%print_interval==0 or ep+1==episodes:
                print(f'Episode {ep+1:5d} | EOS latency={latency*1000:.2f} ms | Full optimum={plan.latency_s*1000:.2f} ms | Tokens={tokens} | Intervals={len(plan.boundaries)} | Solver={solve_ms:.2f} ms | Expanded={plan.expanded:,}')
    except SearchLimitExceeded as exc:
        print(f'UNCERTIFIED episode {len(rows)+1}: {exc}')
        print(f'Completed certified full-profile requests: {len(rows)}/{episodes}. No approximate result substituted.')
        if rows:
            recorder.save(prefix); full_recorder.save(str(prefix)+'_full_plan')
        raise
    history,segments=recorder.save(prefix)
    plot_distribution(history,segments,str(prefix)+'_distribution.png','time_dependent_dijkstra',show)
    full_history,full_segments=full_recorder.save(str(prefix)+'_full_plan')
    plot_distribution(full_history,full_segments,str(prefix)+'_full_plan_distribution.png','time_dependent_dijkstra_full_plan',False)
    latency=np.array([r['latency_ms'] for r in rows]); tokens=np.array([r['generated_tokens'] for r in rows]); valid=tokens>0
    summary=dict(episodes=episodes,certified_full_profile_requests=episodes,
                 mean_latency_ms=float(latency.mean()),std_latency_ms=float(latency.std()),mean_tokens=float(tokens.mean()),
                 aggregate_ms_per_token=float(latency.sum()/tokens.sum()) if tokens.sum()>0 else float('nan'),
                 mean_episode_ms_per_token=float(np.mean(latency[valid]/tokens[valid])) if valid.any() else float('nan'),
                 mean_full_profile_optimal_ms=float(np.mean([r['full_profile_optimal_ms'] for r in rows])),
                 mean_solver_ms_per_request=float(np.mean([r['optimization_ms'] for r in rows])),
                 mean_intervals=float(np.mean([r['intervals'] for r in rows])),
                 mean_expanded_states=float(np.mean([r['expanded_states'] for r in rows])))
    with Path(str(prefix)+'_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary));writer.writeheader();writer.writerow(summary)
    print('\nBASELINE COMPLETE'); print('\n'.join(f'{k}: {v}' for k,v in summary.items()))
    return summary,rows
