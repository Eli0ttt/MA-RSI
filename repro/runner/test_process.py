"""A frozen, task-independent recovery rule for failed history reads."""
import hashlib
import json

RULE = ("When a history read by filename fails, read the current run's index. "
        "Match the requested filename against the indexed attempt's artifacts values, then "
        "use its logical key as label/key/0. Page with next_offset. If no match exists, "
        "record missing evidence instead of guessing another path.")
def policy(revision):
    return dict(schema='formal-test-process-v1',revision=revision,history_recovery=RULE)

def context(arm, revision, path=None, digest=None):
    if arm == 'control' and path is None and digest is None:
        return {}
    if arm != 'transfer' or path is None:
        raise ValueError('Invalid formal Test arm or snapshot')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError('Unexpected formal Test policy')
    obj=json.loads(data)
    if obj==policy(revision):
        return {'history_recovery': RULE}
    if obj.get('schema')!='public-train-advice-v1' or obj.get('revision')!=revision or not obj.get('advice'):
        raise ValueError('Invalid public Train snapshot')
    for row in obj['advice']:
        if set(row)!={'when','action','limit'} or not all(isinstance(v,str) and v.strip() for v in row.values()):
            raise ValueError('Invalid advice fields')
    return {'history_recovery':'Train workflow checks (advisory): '+json.dumps(obj['advice'])}
