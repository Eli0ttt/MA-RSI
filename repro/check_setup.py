"""Verify the public task snapshot and both starting DAGs without inference."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'rsi_exam_tasks/public_manifest.json').read_text())
print('revision', manifest['revision'])
pool = os.environ.get('MODEL_POOL', '').split(',')
if pool != ['deepseek-v4-flash-s1', 'deepseek-v4-flash-s2', 'GLM-5.3-Flash', 'GLM-5.3-W4A8']:
    raise SystemExit('MODEL_POOL differs from the four-model protocol')
if os.environ.get('META_MODEL') != pool[0]:
    raise SystemExit('META_MODEL must be deepseek-v4-flash-s1')

sys.path[:0] = [str(ROOT / 'vendor/agent_engine'), str(ROOT / 'repro/runner')]
from task_runtime import validate_yaml

for split, names in manifest['tasks'].items():
    for name in names:
        task = ROOT / 'rsi_exam_tasks' / split / name
        prefix = task.relative_to(ROOT).as_posix() + '/'
        expected = {k for k in manifest['sha256'] if k.startswith(prefix)}
        actual = {p.relative_to(ROOT).as_posix() for p in task.rglob('*') if p.is_file()}
        if not expected or actual != expected:
            raise SystemExit(f'{name} unexpected or missing files: {sorted(actual ^ expected)}')
        for key in sorted(expected):
            if hashlib.sha256((ROOT / key).read_bytes()).hexdigest() != manifest['sha256'][key]:
                raise SystemExit(f'File hash mismatch: {key}')
        spec = tomllib.loads((task / 'task.toml').read_text())
        print(split, name, 'files', len(expected), 'agent_seconds', spec['agent']['timeout_sec'],
              'metric', spec['scoring']['metric'], spec['scoring']['direction'])

for name in ('parallel_proposals', 'review_revision'):
    path = ROOT / 'repro/seeds/shared' / (name + '.yaml')
    spec, terminal = validate_yaml(path.read_text(), {'openai:deepseek-v4-flash-s2'})
    edges = sum(map(len, spec.topology.reports_to.values()))
    if len(spec.agents) != 4 or edges != 5 or terminal != 'writer':
        raise SystemExit(f'Unexpected starting DAG: {name}')
    print(name, spec.get_execution_levels(), 'edges', edges, 'tools_per_agent', 8)
print('SETUP_OK')
