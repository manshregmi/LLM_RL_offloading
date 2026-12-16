#!/usr/bin/env python3
"""Passive PPO evaluation diagnostics; run from repository root.
Usage: python -u debug_llama_offloading.py plot_assignment.py --checkpoint_path ... --episodes 100
No simulator/runner files are modified. Only use with a committed-action evaluator.
"""
import csv
import functools
import json
import math
import os
from pathlib import Path
import runpy
import sys
from collections import defaultdict, Counter

from simulator.simulator import CloudEdgeSimulator

OUT = Path(os.environ.get('LLAMA_DEBUG_DIR', 'results/llama_sanity'))
OUT.mkdir(parents=True, exist_ok=True)


def clean(x):
    if hasattr(x, 'tolist'):
        return clean(x.tolist())
    if isinstance(x, (list, tuple)):
        return [clean(y) for y in x]
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def jsonval(x):
    return json.dumps(clean(x), separators=(',', ':'))


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def ms(x):
    v = num(x)
    return None if v is None else v * 1000


def getfirst(d, keys):
    return next((d[k] for k in keys if k in d), None)


def loc(x):
    return {0: 'EDGE', 1: 'CLOUD'}.get(x, 'UNKNOWN')


def open_csv(name, cols):
    f = (OUT / name).open('w', newline='')
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    return f, w

nodecols = ('episode layer node branch position bucket eos1 eos2 eos_eligible previous_branch_location '
            'assignment branch_transition bw_MBps bw_Mbps state_contention_raw cloud_pending_arg_ms '
            'contention_tuple_ijk edge_profile_ms cloud_profile_ms destination_profile_size_raw '
            'layer_tx_ms layer_cloud_locals layer_total_ms simulator_time_s').split()
txcols = ('episode layer destination_node destination_segment destination_position source_layer source_node '
          'source_location destination_location bw_MBps bw_Mbps state_contention_raw cloud_pending_arg_ms '
          'contention_tuple_ijk size_getter size_lookup_args data_size_raw tx_item_ms layer_tx_ms layer_total_ms '
          'context').split()
stepcols = ('episode layer segments assignments previous_action eos1 eos2 bw_MBps bw_Mbps state_contention_raw '
            'cloud_pending_arg_ms contention_tuple_ijk layer_tx_ms layer_total_ms simulator_time_s '
            'size_getter_calls tx_items_ms cost_locals').split()
nf, nw = open_csv('llama_nodes.csv', nodecols)
tf, tw = open_csv('transfers.csv', txcols)
sf, sw = open_csv('layers.csv', stepcols)

original = CloudEdgeSimulator.compute_latency
original_next = CloudEdgeSimulator.get_next_state
stats = defaultdict(lambda: {'episode': 1, 'prev': {}, 'positions': {}, 'last_layer': None})
counts = defaultdict(Counter)
buckets = defaultdict(Counter)
observed = Counter()


def position_map(sim):
    p = {}
    running = Counter()
    for layer in range(len(sim.profiling.layers)):
        segments = tuple(sim.get_segment_tuple(layer))
        for j, segment in enumerate(segments):
            if int(segment) in (1, 2):
                running[int(segment)] += 1
                p[(layer, j)] = (int(segment), running[int(segment)])
    print('[DEBUG] LLaMA graph node counts:', dict(running), flush=True)
    if not p:
        raise RuntimeError('No LLaMA segments (1, 2) found; verify graph segment mapping.')
    return p


def inspect_call(sim, state, action, pending, *args, **kwargs):
    # Capture locals from the real cost function; never call it twice.
    target = original.__code__
    last = {}
    getters = []
    events = []
    seen = {}
    consumed_getters = 0
    context_names = ('curr_node','current_node','node_idx','i','p_layer','p_node',
                     'parent_layer','parent_node','parent_loc','curr_loc','output_size',
                     'output_size_kb','input_size','input_size_kb','data_size','tx_time',
                     'transmission_time','transmission_time_s')

    def context(d):
        return {k: clean(d[k]) for k in context_names if k in d}

    def cost_trace(frame, event, arg):
        nonlocal consumed_getters
        if event in ('line', 'return'):
            d = frame.f_locals
            for k in ('transmission_times', 'tx_times', 'transfer_times'):
                arr = d.get(k)
                if isinstance(arr, list):
                    prev_id, prev_n = seen.get(k, (id(arr), 0))
                    if prev_id != id(arr):
                        prev_n = 0
                    for v in arr[prev_n:]:
                        events.append({'seconds': num(v), 'context': context(d),
                                       'getter': getters[-1] if len(getters) > consumed_getters else None})
                        consumed_getters = len(getters)
                    seen[k] = (id(arr), len(arr))
            if event == 'return':
                last.update({k: clean(v) for k, v in d.items()
                             if any(s in k.lower() for s in ('time','latency','bandwidth','cloud','contention','transmission','tx_','rtt','pending','idle','edge'))
                             and isinstance(v, (int,float,list,tuple,dict,bool))})
        return cost_trace

    def get_trace(frame, event, arg):
        if event == 'return':
            d = frame.f_locals
            parent = frame.f_back.f_locals if frame.f_back else {}
            getters.append({'getter': frame.f_code.co_name,
                            'args': {k: clean(v) for k,v in d.items() if k != 'self' and isinstance(v,(int,float,str,tuple))},
                            'size_raw': clean(arg), 'context': context(parent)})
        return get_trace

    def dispatch(frame, event, arg):
        if event == 'call':
            if frame.f_code is target:
                return cost_trace
            if (frame.f_code.co_name in ('get_output_size','get_input_size','get_data_size','get_transfer_size')
                and frame.f_back is not None and frame.f_back.f_code is target):
                return get_trace
        return None

    old_trace = sys.gettrace()
    sys.settrace(dispatch)
    try:
        result = original(sim, state, action, pending, *args, **kwargs)
    finally:
        sys.settrace(old_trace)
    return result, last, getters, events


@functools.wraps(original)
def wrapped(sim, current_state, current_action, cloud_pending_ms, *args, **kwargs):
    info = stats[id(sim)]
    layer = int(sim.get_current_layer_index())
    if not info['positions']:
        info['positions'] = position_map(sim)
    episode = info['episode']
    bw, state_cont, segment, previous = current_state[:4]
    bw = num(bw)
    assignments = [int(v[1]) for v in current_action]
    segments = tuple(sim.get_segment_tuple(layer))
    if len(segments) != len(assignments):
        raise RuntimeError(f'Segment/action count mismatch at layer {layer}: {segments} vs {assignments}')
    eos1 = getattr(sim, 'isEos1', None)
    eos2 = getattr(sim, 'isEos2', None)
    ijk = [getattr(sim, k, None) for k in ('i','j','k')]
    clock = getattr(sim, 'cumulative_time_seconds', None)
    result, cost, getters, events = inspect_call(sim, current_state, current_action, cloud_pending_ms, *args, **kwargs)
    layer_tx = ms(getfirst(cost, ('max_transmission_time','max_transmission_time_s','max_tx_time','transmission_time_s','total_transmission_time','transmission_total_s')))
    txitems = [ms(e['seconds']) for e in events]
    if not events and getters:
        observed['getter_without_tx_item'] += 1
    if layer_tx is None:
        observed['missing_layer_tx_local'] += 1
    observed['layers'] += 1
    shared = dict(episode=episode, layer=layer, eos1=eos1, eos2=eos2,
                  bw_MBps=bw, bw_Mbps=None if bw is None else bw*8,
                  state_contention_raw=clean(state_cont), cloud_pending_arg_ms=clean(cloud_pending_ms),
                  contention_tuple_ijk=jsonval(ijk), layer_tx_ms=layer_tx,
                  layer_total_ms=ms(result), simulator_time_s=clock)
    sw.writerow(dict(shared, segments=jsonval(segments), assignments=jsonval(assignments),
                     previous_action=jsonval(previous), size_getter_calls=jsonval(getters),
                     tx_items_ms=jsonval(txitems), cost_locals=jsonval(cost)))
    cloud_locals = {k:v for k,v in cost.items() if any(x in k for x in ('cloud','contention','idle','pending'))}
    for j, action in enumerate(assignments):
        segment = int(segments[j])
        if segment not in (1, 2):
            continue
        _, pos = info['positions'][(layer,j)]
        branch = f'LLAMA_{segment}'
        flag = eos1 if segment == 1 else eos2
        eligible = None if flag is None else not bool(flag)
        prev = info['prev'].get(branch, 'START')
        current = loc(action)
        transition = f'{prev}->{current}' if prev != current else 'STAY'
        bucket = f'{((pos-1)//50)*50+1:03d}-{((pos-1)//50+1)*50:03d}'
        # These are configured profile values, not necessarily the charged costs.
        profile = sim.profiling
        def read_profile(method):
            try:
                return clean(getattr(profile, method)(layer,j))
            except (AttributeError, KeyError, IndexError, TypeError):
                return None
        row = dict(shared, node=j, branch=branch, position=pos, bucket=bucket,
                   eos_eligible=eligible, previous_branch_location=prev, assignment=current,
                   branch_transition=transition, edge_profile_ms=read_profile('get_node_edge_time'),
                   cloud_profile_ms=read_profile('get_node_cloud_time'),
                   destination_profile_size_raw=read_profile('get_output_size'),
                   layer_cloud_locals=jsonval(cloud_locals))
        nw.writerow(row)
        if eligible is not False:
            counts[(branch,pos)][current] += 1
            buckets[(branch,bucket)][current] += 1
            info['prev'][branch] = current
            if transition != 'STAY':
                print(f'[PLACE] ep={episode} {branch} pos={pos} layer={layer} {transition} '
                      f'bw={bw} MB/s state_cont={state_cont} pending={cloud_pending_ms} ms '
                      f'profile_size_raw={row["destination_profile_size_raw"]} layer_tx={layer_tx} ms '
                      f'layer_total={ms(result)} ms', flush=True)
        else:
            observed['EOS_inactive_assignments'] += 1
    for e in events:
        d = e['context']; g = e['getter'] or {}; gd = g.get('context', {})
        # Prefer the getter call context, which is captured before loop variables advance.
        context = dict(d, **gd)
        j = getfirst(context, ('curr_node','current_node','node_idx','i'))
        j = int(j) if isinstance(j,(int,float)) and 0 <= int(j) < len(assignments) else None
        dst_segment = segments[j] if j is not None else None
        position = info['positions'].get((layer,j), (None,None))[1]
        source = getfirst(context, ('p_layer','parent_layer'))
        source_node = getfirst(context, ('p_node','parent_node'))
        data = g.get('size_raw', getfirst(context, ('output_size','output_size_kb','input_size','input_size_kb','data_size')))
        row = {k: shared[k] for k in ('episode','layer','bw_MBps','bw_Mbps','state_contention_raw','cloud_pending_arg_ms','contention_tuple_ijk','layer_tx_ms','layer_total_ms')}
        row.update(destination_node=j, destination_segment=dst_segment, destination_position=position,
                   source_layer=source, source_node=source_node, source_location=loc(context.get('parent_loc')),
                   destination_location=loc(assignments[j]) if j is not None else loc(context.get('curr_loc')),
                   size_getter=g.get('getter'), size_lookup_args=jsonval(g.get('args')), data_size_raw=data,
                   tx_item_ms=ms(e['seconds']), context=jsonval(context))
        tw.writerow(row)
        observed['transfers'] += 1
        print(f'[TX] ep={episode} layer={layer} dst_node={j} segment={dst_segment} pos={position} '
              f'{row["source_location"]}->{row["destination_location"]} bw={bw} MB/s '
              f'pending={cloud_pending_ms} ms size_raw={data} getter={row["size_getter"]} '
              f'tx={row["tx_item_ms"]} ms', flush=True)
    info['last_layer'] = layer
    return result


@functools.wraps(original_next)
def next_wrapped(sim, *args, **kwargs):
    result = original_next(sim,*args,**kwargs)
    if isinstance(result, tuple) and len(result) >= 2 and bool(result[1]):
        info = stats[id(sim)]
        info['episode'] += 1
        info['prev'].clear()
        observed['completed_episodes'] += 1
    return result


def summary():
    for name, values, keyname in [('node_distribution.csv',counts,'position'),('distribution_50_nodes.csv',buckets,'bucket')]:
        with (OUT/name).open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['branch',keyname,'edge','cloud','total','edge_pct','cloud_pct'])
            if keyname == 'bucket':
                print('\nLLaMA position distribution (EOS-eligible assignments):',flush=True)
            for (branch,k), n in sorted(values.items()):
                a,b=n['EDGE'],n['CLOUD']; total=a+b
                row=[branch,k,a,b,total,round(100*a/total,4) if total else '',round(100*b/total,4) if total else '']
                w.writerow(row)
                if keyname == 'bucket':
                    print(*row,sep=' | ',flush=True)
    for f in (nf,tf,sf): f.close()
    print('[DEBUG] counters:',dict(observed),flush=True)
    print('[DEBUG] files:',OUT.resolve(),flush=True)
    if observed['layers'] == 0:
        print('[WARNING] No compute_latency calls captured. Check evaluator path.',flush=True)
    if observed['missing_layer_tx_local'] or observed['getter_without_tx_item']:
        print('[WARNING] Some cost-local names differ from known simulator versions; inspect layers.csv cost_locals and size_getter_calls; blank does not mean zero.',flush=True)


if __name__ == '__main__':
    if len(sys.argv)<2:
        sys.exit('Usage: python debug_llama_offloading.py plot_assignment.py [evaluation options]')
    target_script = sys.argv[1]
    sys.argv = [target_script] + sys.argv[2:]
    CloudEdgeSimulator.compute_latency = wrapped
    CloudEdgeSimulator.get_next_state = next_wrapped
    try:
        runpy.run_path(target_script,run_name='__main__')
    finally:
        CloudEdgeSimulator.compute_latency = original
        CloudEdgeSimulator.get_next_state = original_next
        summary()
