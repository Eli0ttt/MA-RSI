"""Read-only integrity checks for public Train results before distillation."""
import argparse
import json
from pathlib import Path

from core.evaluation.tasks import TRAIN_TASKS
from core.experience.observation import read, rows
from core.experience.rolling import replay
from core.search.evolution import config_pool
from core.search.protocol import read_protocol, sha


def verify(run):
    protocol = read_protocol(run)
    state = read(run/'run.json')
    events = rows(run/'events.jsonl')
    attempts, _ = config_pool(run, events)
    counted = [a for a in attempts.values() if a['valid'] and a['counted']]
    target = protocol['effective_version_limit']
    for label, item in attempts.items():
        n = item['history_through']
        memory = (json.dumps(replay(run,n), ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode() if n else b''
        if sha((run/label/'history_index.json').read_bytes()+b'\0'+memory) != item['history_sha256']:
            raise ValueError(f'{label} history mismatch')
    print(run.name, state['status'], state['stop_reason'], f'{len(counted)}/{target}',
          'attempts', len(attempts), 'budget', state.get('output_budget'))
    if (state['status'] != 'completed' or len(counted) != target or
            len({a['solver_identity'] for a in counted}) != target or
            state['valid_versions'] != target or state['attempts'] != len(attempts)):
        raise ValueError('Incomplete or inconsistent public run')
    budget = state.get('output_budget', {})
    if 'output_token_limit' in protocol and (budget.get('limit') != protocol['output_token_limit']
            or budget['pending'] or not 0 <= budget['charged'] <= budget['limit']):
        raise ValueError('Invalid output accounting')
    selection = read(run/'public_selection.json')
    winner = selection.get('winner') or {}
    if selection['status'] != 'frozen' or winner.get('label') not in {a['label'] for a in counted}:
        raise ValueError('No verified frozen selection')
    for suffix, key in [('py','solver_sha256'), ('yaml','config_sha256')]:
        if sha((run/'final'/('selected.'+suffix)).read_bytes()) != winner[key] or (
                attempts[winner['label']][key] != winner[key]):
            raise ValueError('Frozen artifact mismatch')
    print('VERIFIED', run.name, winner['label'], 'signed score', winner['public_score'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('tasks', nargs='*')
    args = parser.parse_args()
    failed = []
    for task in args.tasks or TRAIN_TASKS:
        if task not in TRAIN_TASKS:
            parser.error('Unknown Train task')
        try:
            verify(args.batch/task)
        except (ValueError, OSError, KeyError, TypeError) as error:
            print('NOT_READY',task,error)
            failed.append(task)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
