"""Bounded, evidence-linked memory that remains inside one run."""
from core.experience.observation import read
from core.search.protocol import write_json


def update_summary(run, row, observation, proposal):
    path = run/'run_memory.json'
    memory = read(path) if path.is_file() else dict(attempts=0, counts={}, patterns={}, recent=[])
    outcome = 'accepted' if row['counted'] else 'duplicate' if row['valid'] else 'failed'
    memory['attempts'] += 1
    memory['counts'][outcome] = memory['counts'].get(outcome, 0) + 1
    diagnosis = observation.get('diagnosis') or {}
    entry = dict(attempt=row['label'], action=proposal['prediction']['action'] if proposal else 'initial',
                 outcome=outcome, score=row.get('metric'), delta=observation.get('score_delta'),
                 generation_s=round(row['generation_elapsed_s'], 1),
                 public_check_s=row.get('selfcheck_elapsed_s'), fault=observation.get('fault'),
                 evidence=observation['evidence_refs'][:5], diagnosis=diagnosis,
                 node_requests=observation.get('node_effort'),
                 adoption=observation.get('adoption'))
    memory['recent'] = (memory['recent'] + [entry])[-5:]
    if outcome == 'accepted' and (not memory.get('best') or entry['score'] > memory['best']['score']):
        memory['best'] = entry
    for pattern in observation.get('signals', []):
        kind = pattern['kind']
        counts = memory['patterns'].setdefault(kind, dict(count=0, last=None, previous=None))
        counts.update(count=counts['count']+1, previous=counts['last'],
                      last={'attempt':row['label'], 'node':pattern.get('node'), 'evidence':pattern['evidence']})
    write_json(path, memory)
