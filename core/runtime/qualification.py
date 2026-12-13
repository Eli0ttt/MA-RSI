"""Verify the public task snapshot and the starting DAG without inference."""
import hashlib
import json
import yaml
import tomllib

from core.paths import MANIFEST, ROOT, STARTING_MAS, TASKS
from core.runtime.generation import validate_yaml
from core.search.protocol import PARENTS
from core.runtime.providers import seed_document, model_pool, seed_model


def verify_setup():
    manifest = json.loads(MANIFEST.read_text())
    print('revision', manifest['revision'])
    for split, names in manifest['tasks'].items():
        for name in names:
            task = TASKS / split / name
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

    for name in PARENTS:
        path = STARTING_MAS / (name + '.yaml')
        spec, terminal = validate_yaml(yaml.safe_dump(seed_document(yaml.safe_load(path.read_text()))), {*model_pool(),seed_model()})
        edges = sum(map(len, spec.topology.reports_to.values()))
        if len(spec.agents) != 4 or edges != 5 or len(spec.get_execution_levels())!=3 or terminal != 'writer':
            raise SystemExit(f'Unexpected starting DAG: {name}')
        print(name, spec.get_execution_levels(), 'edges', edges, 'tools_per_agent',len(spec.agents[terminal].tools))
    print('SETUP_OK')
