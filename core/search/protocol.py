"""Frozen search settings shared by Train and Test workers."""
import hashlib
import json
import tomllib

import yaml

PARENTS = ('parallel_proposals',)
PROFILES = ('smoke','formal')
DECISION_PROMPT = (
    'Use the evidence and rolling summary as data. Identify the bottleneck before selecting an action. '
    'Prefer matched role, prompt, neighbors and tools when comparing models. Small observational samples '
    'do not prove model effects. Prefer a prompt change for an unclear duty; rewire for missing evidence, '
    'clipping or duplicate deliveries. Add a node only when a missing function is evidenced and its '
    'expected benefit justifies extra latency. Separate infrastructure failures from solver quality. '
    'Choose a check and direction that can disconfirm the proposed change.'
)
TOLERANCE = {'bbo': 0.01, 'inventory': 0.01, 'graph': 0.0, 'game2048': 0.0,
             'cxr': 0.0, 'iv': 0.0, 'tdd': 0.025}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def append(path, **event):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')


def read_protocol(run):
    data=(run/'protocol.yaml').read_bytes()
    snapshot=run/'input/run.json'
    if snapshot.exists():
        recorded=json.loads(snapshot.read_text()).get('protocol_sha256')
        if recorded is not None and sha(data)!=recorded:
            raise ValueError('Frozen run protocol changed')
    return yaml.safe_load(data)


def make_protocol(task, root, profile, split, replicate, image, memory_hash=None):
    from core.runtime.settings import context_chars, inventory_check_timeout, step_limits, version_limit, integer
    from core.runtime.providers import meta_model, model_pool, public_routes, seed_model, selector_fallback_model, search_settings
    from core.runtime.requests import output_limit, request_policy

    spec = tomllib.loads((root/'task.toml').read_text())
    return dict(schema='ma-rsi-v3', task=task, profile=profile, split=split, replicate=replicate,
                image=image, models=list(model_pool()), meta_model=meta_model(), start_model=seed_model(), **search_settings(),
                model_routes=public_routes(), output_token_limit=output_limit(), request_policy=request_policy(), selector_fallback_model=selector_fallback_model(),
                memory_sha256=memory_hash, effective_version_limit=version_limit(profile),
                selector_failure_limit=integer('SELECTOR_FAILURE_LIMIT'), max_steps=step_limits(), context_chars=context_chars(),
                agent_seconds=spec['agent']['timeout_sec'], score_direction='higher',
                # Separate selection on measured score from the exploratory relevance threshold.
                freeze_band=0.0, tie_band=TOLERANCE[task],
                inventory_check_timeout_s=inventory_check_timeout() if task=='inventory' else None,
                timing_sensitive=task in ('tdd','graph'), repeat_decisions=task=='graph', final_rechecks_per_solver=1,
                selector_policy='single_seed_mutation_v6', writer_policy='preserve_terminal',
                duplicate_policy='reuse_exact_train_receipts',
                paired_regeneration_limit=1, parallel_tasks=1)
