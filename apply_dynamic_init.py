"""Run from the repository root to fix RL-COT episode initialization."""
import ast
from datetime import datetime
from pathlib import Path
import shutil

RUNNER = Path('runner/run_ppo_cot_v1.py')
MODEL = Path('models/unified_ppo_cot_v1.py')

NEW_INITIAL_STATE = '''def create_initial_state(simulator):
    """Reset once, then observe the actual initial environment."""
    simulator.reset_layer_count()
    simulator.reset_episode_time()

    layer = simulator.get_current_layer_index()
    nodes = simulator.profiling.get_num_nodes(layer)

    # Estimate the first layer's cloud cost without executing it.
    action_matrix = np.zeros((nodes, 2), dtype=int)
    action_matrix[:, 0] = layer
    action_matrix[:, 1] = 1

    cloud_cost, bandwidth = simulator.get_next_state_cloud_waiting_time(
        layer, action_matrix, isAllCloud=False
    )

    return (
        float(bandwidth),
        float(cloud_cost),
        simulator.get_segment_tuple(layer),
        None,
    )'''


def patch_runner(source):
    tree = ast.parse(source)
    matches = [n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == 'create_initial_state']
    if len(matches) != 1:
        raise RuntimeError('Expected exactly one create_initial_state function')
    fn = matches[0]
    # Refuse to patch a different or already updated version.
    old = ast.get_source_segment(source, fn)
    if 'bandwidth = 12' not in old or 'cloud_contention = 0.0' not in old:
        raise RuntimeError('Initial state differs from the verified original; inspect before patching')
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:fn.lineno-1]) + NEW_INITIAL_STATE + '\n' + ''.join(lines[fn.end_lineno:])


def patch_model(source):
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'UnifiedPPOCOT']
    if len(classes) != 1:
        raise RuntimeError('Expected one UnifiedPPOCOT class')
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef)
               and n.name == 'start_episode']
    if len(methods) != 1:
        raise RuntimeError('Expected one start_episode method')
    fn = methods[0]
    body = fn.body
    if ast.get_docstring(fn) is not None:
        body = body[1:]
    expected = ['self.simulator.reset_layer_count()', 'self.simulator.reset_episode_time()']
    if len(body) < 3 or [ast.unparse(n) for n in body[:2]] != expected:
        raise RuntimeError('start_episode differs from verified version; inspect before patching')
    start, end = body[0].lineno-1, body[1].end_lineno
    lines = source.splitlines(keepends=True)
    indent = ' ' * body[0].col_offset
    return ''.join(lines[:start]) + indent + '# Simulator already reset by create_initial_state().\n' + ''.join(lines[end:])


def main():
    originals = {p: p.read_text() for p in (RUNNER, MODEL)}
    updated = {RUNNER: patch_runner(originals[RUNNER]),
               MODEL: patch_model(originals[MODEL])}
    # Validate both files before writing either.
    for path, source in updated.items():
        compile(source, str(path), 'exec')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for path in originals:
        backup = path.with_name(path.name + '.before_dynamic_init_' + stamp + '.bak')
        shutil.copy2(path, backup)
        print('Backup:', backup)
    for path, source in updated.items():
        path.write_text(source)
        print('Updated:', path)
    print('Both files passed Python syntax validation.')
    print('No model architecture, reward, or EOS logic was changed.')


if __name__ == '__main__':
    main()
