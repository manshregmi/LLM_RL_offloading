"""Record PPO-COT training assignments and plot them without policy inference."""
import argparse
from pathlib import Path

import numpy as np


class AssignmentRecorder:
    """One row per episode; columns correspond to (layer, node)."""

    def __init__(self, profiling, episodes):
        self.graph = str(profiling.graph_index)
        self.layer_columns = {}
        segments = []
        for layer in range(len(profiling.layers)):
            matches = [b for b in profiling.model_boundary_layers
                       if b[0] <= layer <= b[1]]
            if len(matches) != 1:
                raise ValueError(f'Expected one segment boundary for layer {layer}')
            ids = tuple(map(int, matches[0][2]))
            n = profiling.get_num_nodes(layer)
            if len(ids) != n:
                raise ValueError(f'Layer {layer}: {n} nodes but {len(ids)} segment IDs')
            start = len(segments)
            self.layer_columns[layer] = slice(start, start + n)
            segments.extend(ids)
        self.segment_ids = np.asarray(segments, dtype=np.int32)
        self.history = np.full((episodes, len(segments)), -1, dtype=np.int8)
        self.completed = 0
        self.current = None

    def begin_episode(self):
        if self.current is not None or self.completed >= len(self.history):
            raise RuntimeError('Invalid episode start')
        self.current = self.history[self.completed]

    def record(self, layer, action_matrix):
        if self.current is None:
            raise RuntimeError('Call begin_episode first')
        layer = int(layer)
        actions = np.asarray(action_matrix)
        target = self.current[self.layer_columns[layer]]
        if actions.shape != (len(target), 2):
            raise ValueError(f'Unexpected action shape at layer {layer}: {actions.shape}')
        if not np.all(actions[:, 0] == layer) or not np.all(np.isin(actions[:, 1], (0, 1))):
            raise ValueError(f'Invalid assignments at layer {layer}')
        if np.any(target != -1):
            raise RuntimeError(f'Layer {layer} recorded twice in one episode')
        target[:] = actions[:, 1]

    def end_episode(self):
        if self.current is None or not np.any(self.current >= 0):
            raise RuntimeError('No assignments recorded for episode')
        self.completed += 1
        self.current = None

    def save(self, prefix):
        if self.current is not None or self.completed == 0:
            raise RuntimeError('Finish at least one episode before saving')
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        history_path = Path(str(prefix) + '_assignments.npy')
        segments_path = Path(str(prefix) + '_segments.npy')
        np.save(history_path, self.history[:self.completed], allow_pickle=False)
        np.save(segments_path, self.segment_ids, allow_pickle=False)
        print(f'Assignment history: {history_path} ({self.completed} episodes)')
        print(f'Segment mapping: {segments_path}')
        return history_path, segments_path


def segment_labels(segment_ids):
    ids = sorted(set(map(int, segment_ids)))
    bart_ids = [s for s in ids if s >= 3]
    names = {0: 'YOLOS', 1: 'LLAMA 1', 2: 'LLAMA 2'}
    names.update({s: ('BART' if len(bart_ids) == 1 else f'BART {i+1}')
                  for i, s in enumerate(bart_ids)})
    return ids, [names.get(s, f'Segment {s}') for s in ids]


def plot_history(history_path, segments_path, output_path=None, show=False):
    import matplotlib.pyplot as plt
    history = np.load(history_path, allow_pickle=False)
    segments = np.load(segments_path, allow_pickle=False)
    if history.ndim != 2 or segments.shape != (history.shape[1],):
        raise ValueError('Assignment history and segment mapping do not match')
    if history.shape[0] == 0 or not np.all(np.isin(history, (-1, 0, 1))):
        raise ValueError('Empty or invalid assignment history')
    ids, labels = segment_labels(segments)
    edge_pct, cloud_pct = [], []
    print(f'\nTraining episodes: {history.shape[0]}')
    print(f'Assignment matrix: {history.shape}')
    print(f'Unrecorded node slots (excluded): {np.count_nonzero(history == -1)}')
    print('\nAssignment distribution across all recorded training episodes:')
    for s, label in zip(ids, labels):
        values = history[:, segments == s]
        edge = int(np.count_nonzero(values == 0))
        cloud = int(np.count_nonzero(values == 1))
        total = edge + cloud
        if total == 0:
            raise ValueError(f'No assignments recorded for {label}')
        edge_pct.append(100 * edge / total)
        cloud_pct.append(100 * cloud / total)
        print(f'{label:10s}: edge={edge}, cloud={cloud}, '
              f'edge={edge_pct[-1]:.1f}%, cloud={cloud_pct[-1]:.1f}%')
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for shift, values, label, color in [(-.175, edge_pct, 'Edge', '#355C7D'),
                                        (.175, cloud_pct, 'Cloudlet', '#6C9BCF')]:
        bars = ax.bar(x + shift, values, .35, label=label, color=color)
        ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9)
    ax.set_ylabel('Percentage of assignments (%)')
    ax.set_title(f'Assignment distribution during training ({history.shape[0]:,} episodes)',
                 fontweight='bold', pad=15)
    ax.set_xticks(x, labels, rotation=45, ha='right')
    ax.set_ylim(0, 112)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=2,
              framealpha=1.0, edgecolor='lightgray')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    if output_path is None:
        output_path = str(history_path).removesuffix('_assignments.npy') + '_distribution.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'Plot saved as {output_path}')
    if show:
        plt.show()
    plt.close(fig)
    return edge_pct, cloud_pct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', required=True, help='Path to *_assignments.npy')
    parser.add_argument('--segments', default=None, help='Path to *_segments.npy')
    parser.add_argument('--output', default=None)
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()
    if args.segments is None and not args.history.endswith('_assignments.npy'):
        parser.error('Specify --segments for a nonstandard history filename')
    segments = args.segments or args.history.removesuffix('_assignments.npy') + '_segments.npy'
    plot_history(args.history, segments, args.output, args.show)


if __name__ == '__main__':
    main()
