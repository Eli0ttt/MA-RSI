"""Finish the preregistered fifth Inventory slot in two isolated prefix snapshots."""
import argparse
import fcntl
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import time

import yaml
from bbo_probe import attempt_recorder, digest, save
from inventory_fork import POLICY_SHA, TASK, fingerprint
from inventory_prefix import audit
from local_observation import changes, evidence, read, rows
from next_candidate import plan, signature


def intervention(branch, report, rule):
    parent = report['parent']
    row, cfg, _ = evidence(branch, parent)
    action = rule['action']
    node = action['inspect_direct_upstream']
    binding = cfg['agents'][node]
    if row['team'] != rule['template'] or binding['model_id'] != action['compare_from']:
        raise ValueError('Rule parent or binding differs from the preregistration')
    binding['model_id'] = action['compare_to']
    return dict(parent=parent, team=row['team'], candidate=cfg, parent_score=row['metric'],
                diff=[dict(field=f'agents.{node}.model_id', before=action['compare_from'], after=binding['model_id'])],
                prediction=dict(action=f"model/{node}/{binding['model_id']}", local_test='valid_distinct',
                                expected=True, score_direction='up'), rule_id=rule['rule_id'])


def check_snapshot(branch, prefix, history, expected):
    if read(branch/'reader_check/history_index.json') != history:
        raise ValueError('Branch history differs')
    artifacts = {}
    inputs = {p.name: digest(p) for p in (prefix/'input').iterdir()}
    if inputs != {p.name: digest(p) for p in (branch/'input').iterdir()}:
        raise ValueError('Branch inputs differ')
    for entry in history:
        for key, name in entry['artifacts'].items():
            relative = Path(entry['label'])/name
            original = digest(prefix/relative)
            if digest(branch/relative) != original:
                raise ValueError(f'Changed frozen artifact {relative}')
            artifacts[entry['label']+'/'+key] = original
    if fingerprint(dict(index=history, artifacts=artifacts, inputs=inputs)) != expected:
        raise ValueError('Snapshot digest differs')


def work(branch, report, rule, selector):
    started = time.monotonic()
    seconds = report['remaining_seconds_per_arm']
    history = read(branch/'reader_check/history_index.json')
    versions = list(report['versions'])
    info = read(branch/'input/run.json')
    attempt, checkpoint, log = attempt_recorder(branch, report['seed'], info['public_image'], True,
        TASK, history, versions, 5, started, seconds)
    proposal = selector(branch) if branch.name == 'control' else intervention(branch, report, rule)
    parent = next(entry for entry in history if entry['label'] == proposal['parent'])
    save(branch/'decision.json', proposal)
    for _ in range(info['attempt_limit_per_slot']):
        if time.monotonic()-started >= seconds or attempt(parent['team'], parent, proposal):
            break
    checkpoint('completed' if len(versions) == 5 else 'partial')


def measure(branch, report):
    decision = branch/'decision.json'
    result = dict(versions=4, attempts=0, action=None, best=None)
    if decision.exists():
        proposal = read(decision)
        result['action'] = [proposal['parent'], signature(proposal['candidate'])]
    known = {v['solver_sha256'] for v in report['versions']}
    scores = [v['metric'] for v in report['versions']]
    events = rows(branch/'events.jsonl')
    new_labels = {e['label'] for e in events if e['event']=='attempt_started'} - {
        h['label'] for h in read(branch/'reader_check/history_index.json')}
    result['attempts'] = len(new_labels)
    for event in events:
        if event['event'] != 'attempt_finished' or event['label'] not in new_labels:
            continue
        row, cfg, _ = evidence(branch, event['label'])
        counted = row['valid'] and row['solver_sha256'] not in known
        if (row['counted'] != counted or any(event.get(k)!=v for k,v in row.items())
                or row['parent'] != proposal['parent'] or changes(cfg, proposal['candidate'])):
            raise ValueError('Arm receipt, count or action differs')
        if counted:
            known.add(row['solver_sha256'])
            scores.append(row['metric'])
    result['versions'] = len(scores)
    if len(scores)>5 or len(new_labels)>2:
        raise ValueError('Exceeded preregistered slot budget')
    if len(scores)==5:
        result['best'] = max(scores)
    return result


def compare(arms):
    control, rule = arms['control'], arms['intervention']
    effect = None
    if any(a['best'] is None or a.get('error') for a in arms.values()):
        status = 'incomplete_pair'
    elif control['action'] == rule['action']:
        status = 'identical_action'
    else:
        effect = rule['best'] - control['best']
        status = 'positive' if effect>0 else 'counterevidence' if effect<0 else 'tie'
    return dict(status=status, paired_effect=effect, arms=arms, promotion=False)


def paired(pair, policy, selector=plan):
    prefix = pair/'shared'
    stored = read(pair/'prefix_report.json')
    if fingerprint(policy)!=POLICY_SHA or stored['seed'] not in policy['validation']['seeds']:
        raise ValueError('Unknown policy or seed')
    report = audit(prefix, policy, stored['seed'])
    if any(stored[k]!=v for k,v in report.items() if k not in ('shared_seconds','remaining_seconds_per_arm')):
        raise ValueError('Saved prefix report differs from audited history')
    if not report['eligible']:
        return dict(status=report['status'], seed=report['seed'], paired_effect=None, arms={}, promotion=False)
    info = read(prefix/'input/run.json')
    elapsed = stored['shared_seconds']
    remaining = info['agent_seconds'] - elapsed
    if (not math.isfinite(elapsed) or elapsed < report['shared_seconds'] or
            max(0,remaining)!=stored['remaining_seconds_per_arm'] or info['attempt_limit_per_slot']!=2):
        raise ValueError('Frozen budget differs')
    if info['models']!=policy['validation']['pool'] or os.environ['MODEL_POOL'].split(',')!=info['models']:
        raise ValueError('Model pool differs')
    report['remaining_seconds_per_arm'] = max(0,remaining)
    if (digest(TASK/'task.toml')!=info['task_toml_sha256']
            or digest(TASK/'environment/methods/main/solver.py')!=info['starter_sha256']
            or digest(TASK/'instruction.md')!=digest(prefix/'input/instruction.md')):
        raise ValueError('Inventory task differs from the shared prefix')
    if selector is plan and (os.environ.get('META_MODEL')!=info['meta_model']
            or os.environ.get('OPENAI_BASE_URL')!='http://183.230.173.202:36789/v1'):
        raise ValueError('Expected the internal model gateway and frozen meta model')
    os.environ['MA_RSI_PROBE_IMAGE'] = info['public_image']
    history = read(prefix/'prefix_history.json')
    branches = pair/'branches'
    hashes = read(branches/'digests.json')
    if hashes!=stored['history_digests'] or len(set(hashes.values()))!=1:
        raise ValueError('Branch digest mismatch')
    arms = {}
    for name in ('control','intervention'):
        branch = branches/name
        check_snapshot(branch, prefix, history, hashes[name])
        # The existence of the copied ledger reserves this arm, including across interruptions.
        # Reopening it audits completed attempts without granting fresh time or retries.
        ledger = branch/'events.jsonl'
        outcome = branch/'worker.json'
        if not ledger.exists():
            staged = branch/'prefix_events.tmp'
            shutil.copyfile(prefix/'events.jsonl',staged)
            staged.replace(ledger)
            worker = multiprocessing.get_context('fork').Process(
                target=work, args=(branch, report, policy['rules'][0], selector))
            if remaining>0:
                worker.start()
                worker.join(remaining)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
                    error = 'time_limit'
                else:
                    error = None if worker.exitcode==0 else 'worker_failed'
            else:
                error = 'time_limit'
            save(outcome, dict(error=error))
        arm = measure(branch, report)
        arm['error'] = read(outcome)['error'] if outcome.exists() else 'interrupted'
        arms[name] = arm
    return dict(seed=report['seed'], policy_sha256=POLICY_SHA, history_digest=hashes['control'],
                remaining_seconds_per_arm=report['remaining_seconds_per_arm'], **compare(arms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair',type=Path)
    parser.add_argument('policy',type=Path)
    args = parser.parse_args()
    with (args.pair/'.prefix.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report = paired(args.pair, read(args.policy))
        if report['arms']:
            save(args.pair/'paired_report.json', report)
        print(json.dumps(report, ensure_ascii=False))

if __name__=='__main__':
    main()
