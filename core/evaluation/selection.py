"""Comparable public receipts for parent selection and the final freeze."""
import ast
import math
from statistics import median
import subprocess
import time

from core.experience.observation import evidence, read, rows
from core.search.protocol import append, read_protocol, sha, write_json


def case_scores(receipt):
    """Use genuine matched instances, with higher values always better."""
    for key, sign in [('per_graph', -1), ('per_device', -1), ('per_seed', 1), ('by_case', 1)]:
        if key in receipt:
            return {str(case): sign*float(value) for case, value in receipt[key].items()}
    if receipt.get('metric') == 'negative_weighted_log_visible_cost':
        return {
            case['case_id']: -.75*math.log(case['peak_tdd_nodes'])
                             -.25*math.log(case['contraction_time_seconds'])
            for case in receipt['cases']
        }
    return {}


def weakest(receipt):
    cases = case_scores(receipt)
    if cases:
        return min(cases.values())
    if 'per_site' in receipt:
        return min(row['sensitivity']-row['brier'] for row in receipt['per_site'].values())
    if 'score_anytime' in receipt:
        return min(receipt['score_anytime'], receipt['score_final'])
    return None


def measurements(run, result):
    events = rows(run/'events.jsonl')
    if result.get('duplicate_of'):
        original=read(run/result['duplicate_of']/'result.json')
        if not original['valid'] or (original.get('solver_identity') or original['solver_sha256']) != (
                result.get('solver_identity') or result['solver_sha256']):
            raise ValueError('Duplicate solver receipt refers to a different executable identity')
        result=original
    scores = [result['metric']]
    cases = [case_scores(result['selfcheck'])]
    for item in events:
        if (item['event']=='public_recheck' and item['kind']=='decision'
                and item['solver_sha256']==result['solver_sha256'] and item['valid']):
            scores.append(item['receipt']['score'])
            cases.append(case_scores(item['receipt']))
    common = set.intersection(*(set(values) for values in cases))
    return dict(score=median(scores), spread=max(scores)-min(scores), samples=len(scores),
                cases={key:median(v[key] for v in cases) for key in sorted(common)})


def unresolved(left,right,protocol):
    if not protocol['timing_sensitive']:
        return False
    gap=abs(left['score']-right['score'])
    missing=min(left['samples'],right['samples'])<2
    if protocol.get('repeat_decisions'):
        return missing or gap<=(left['spread']+right['spread'])/2
    return missing and gap<=protocol['tie_band']


def regeneration_comparison(run, control, treatment, protocol):
    if not control['valid'] or not treatment['valid']:
        return dict(score_delta=None,conclusion='unknown',comparison_reason='incomplete_pair')
    if control['history_sha256']!=treatment['history_sha256']:
        return dict(score_delta=None,conclusion='unknown',comparison_reason='different_history')
    if (control.get('solver_identity') or control['solver_sha256']) == (treatment.get('solver_identity') or treatment['solver_sha256']):
        return dict(score_delta=0.0,conclusion='unknown',comparison_reason='identical_solver')
    left,right=measurements(run,control),measurements(run,treatment)
    delta=right['score']-left['score']
    band=protocol['tie_band']
    if unresolved(left,right,protocol):
        return dict(score_delta=delta,conclusion='unknown',comparison_reason='timing_unresolved')
    return dict(score_delta=delta,conclusion='up' if delta>band else 'down' if delta < -band else 'flat',
                comparison_reason='distinct_solver_same_history')


def recheck(run, result, evaluate, deadline, kind):
    label = result['label']
    source = run/label/'candidate_solver.py'
    protocol = read_protocol(run)
    if sha(source.read_bytes()) != result['solver_sha256']:
        raise ValueError('Recheck source hash changed')
    for event in rows(run/'events.jsonl'):
        if (event['event']=='public_recheck' and event['kind']==kind
                and event['solver_sha256']==result['solver_sha256']):
            return event
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Official research time exhausted')
    work = run/'final'/'rechecks'/kind/label
    work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    event = dict(event='public_recheck', kind=kind, evaluation_kind='recheck',
                 label=label, attempt_id=label, image=protocol['image'],
                 solver_sha256=result['solver_sha256'], valid=False)
    try:
        receipt = evaluate(source,work,protocol['image'],remaining)
        if not math.isfinite(receipt['score']):
            raise ValueError('Nonfinite public score')
        event.update(valid=True,receipt=receipt)
    except (ValueError, RuntimeError, TimeoutError, OSError, subprocess.SubprocessError) as exc:
        event.update(error=str(exc), error_type=type(exc).__name__)
    event['elapsed_s'] = time.monotonic()-started
    stderr=work/'selfcheck.stderr'
    if stderr.is_file() and not stderr.stat().st_size:
        stderr.unlink()
    append(run/'events.jsonl',**event)
    return event


def decision_rechecks(run, first, second, evaluate, deadline):
    protocol = read_protocol(run)
    if not protocol['timing_sensitive']:
        return
    if not protocol.get('repeat_decisions') and abs(first['metric']-second['metric']) > protocol['tie_band']:
        return
    if (first.get('solver_identity') or first['solver_sha256']) == (
            second.get('solver_identity') or second['solver_sha256']):
        return
    for result in (first,second):
        if deadline>time.monotonic():
            original=read(run/result['duplicate_of']/'result.json') if result.get('duplicate_of') else result
            recheck(run,original,evaluate,deadline,'decision')


def specialization_flags(source,receipt):
    """Find exact visible IDs embedded as lookup keys or in comparisons."""
    case_ids=set(case_scores(receipt))
    if not case_ids:
        return []
    integers={int(key) for key in case_ids if key.isdecimal() and int(key)>10000}
    strings={key for key in case_ids if not key.isdecimal() and len(key)>=4}
    tree=ast.parse(source.read_text())
    findings=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.Compare):
            candidates=node.comparators+[node.left]
        elif isinstance(node,ast.Dict):
            candidates=[key for key in node.keys if key is not None]
        else:
            continue
        for expression in candidates:
            ordinary_nodes=(ast.Constant,ast.Tuple,ast.List,ast.Set,ast.Dict)
            if not isinstance(expression,ordinary_nodes):
                continue
            for item in ast.walk(expression):
                if (isinstance(item,ast.Constant) and
                    ((type(item.value) is str and item.value in strings)
                     or (type(item.value) is int and item.value in integers))):
                    findings.add(item.lineno)
    return sorted(findings)



def save_partial_best(run, versions, reason):
    """Keep a verified public observation available after an incomplete run."""
    if not versions:
        return
    best = max(versions,key=lambda row:row['metric'])
    evidence(run,best['label'])
    write_json(run/'partial_best.json',dict(**best,status='public_only_partial',reason=reason,
               source=f"{best['label']}/candidate_solver.py"))


def finalize(run, evaluate, deadline):
    protocol = read_protocol(run)
    summary = read(run/'run.json')
    output = run/'public_selection.json'
    if output.exists():
        prior = read(output)
        winner = prior['winner']
        if winner:
            evidence(run,winner['label'])
            if sha((run/'final/selected.py').read_bytes()) != winner['solver_sha256']:
                raise ValueError('Frozen solver changed')
        return prior
    if len(summary['versions']) != protocol['effective_version_limit']:
        raise ValueError('Final review needs the frozen version set')
    freeze = run/'final'
    freeze.mkdir(exist_ok=True)
    locked = freeze/'versions.json'
    if locked.exists() and read(locked)!=summary['versions']:
        raise ValueError('Version set changed after it was frozen')
    write_json(locked,summary['versions'])
    ranking = []
    exhausted = False
    for version in summary['versions']:
        label = version['label']
        original, _, _ = evidence(run,label)
        rechecked = None
        if deadline > time.monotonic():
            rechecked = recheck(run,original,evaluate,deadline,'final')
        if rechecked is None or (not rechecked['valid'] and deadline<=time.monotonic()):
            exhausted = True
        confirmed = rechecked and rechecked['valid']
        receipts = [original['selfcheck'], rechecked['receipt']] if confirmed else [original['selfcheck']]
        if protocol.get('repeat_decisions'):
            decisions=[x for x in rows(run/'events.jsonl') if x['event']=='public_recheck'
                       and x['kind']=='decision' and x['label']==label and x['valid']]
            receipts.extend(x['receipt'] for x in decisions)
        scores = [r['score'] for r in receipts]
        components = [weakest(r) for r in receipts]
        flags=specialization_flags(run/label/'candidate_solver.py',original['selfcheck'])
        exclusion=('visible_case_id_lookup' if flags else None) if confirmed else (
            'deadline' if exhausted else 'failed_public_recheck')
        ranking.append(dict(**version, sample_scores=scores, recheck=rechecked, score=median(scores),
                            worst=min(components) if all(v is not None for v in components) else None,
                            spread=max(scores)-min(scores),
                            elapsed_s=original.get('selfcheck_elapsed_s',0)+(rechecked or {}).get('elapsed_s',0),
                            specialization_lines=flags,exclusion=exclusion))
    eligible = [row for row in ranking if row['exclusion'] is None]
    selected = None
    if eligible and not exhausted:
        best = max(row['score'] for row in eligible)
        tied = [row for row in eligible if best-row['score'] <= protocol.get('freeze_band',protocol['tie_band'])]
        selected = min(tied,key=lambda r: (
            -(r['worst'] if r['worst'] is not None else r['score']),
            r['spread'],r['elapsed_s'],r['solver_sha256']))
    winner = None
    if selected:
        label = selected['label']
        source = run/label/'candidate_solver.py'
        data = source.read_bytes()
        if sha(data) != selected['solver_sha256']:
            raise ValueError('Winner source changed')
        (freeze/'selected.py').write_bytes(data)
        config_data=(run/label/'config.yaml').read_bytes()
        if sha(config_data)!=selected['config_sha256']:
            raise ValueError('Winner config changed')
        (freeze/'selected.yaml').write_bytes(config_data)
        winner = dict(label=label,source=label+'/candidate_solver.py',config=label+'/config.yaml',
                      public_score=selected['score'],solver_sha256=selected['solver_sha256'],
                      config_sha256=selected['config_sha256'])
    peak = max(ranking,key=lambda row:row['metric'])
    initial_public_best = {key:peak[key] for key in ('label','metric','solver_sha256','config_sha256')}
    result = dict(initial_public_best=initial_public_best, status='frozen' if winner else ('partial_review' if exhausted else 'recheck_disagreement'),
                  winner=winner, ranking=ranking, policy=protocol, image=protocol['image'])
    write_json(output,result)
    return result
