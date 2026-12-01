"""Freeze the BBO public winner in its own run. Never invoke a model or a hidden grader."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid

from continuous_visible import parse_selfcheck_output
from local_observation import evidence, read, rows
from task_visible import command

POLICY = {'version': 'bbo-public-v1', 'absolute_tie_band': 0.01,
          'ranking_in_band': ['max_min_anytime_final', 'higher_score', 'earlier_attempt'],
          'retest': 'one same-source same-image public check per contender if at least two in band'}


INVENTORY_POLICY = dict(POLICY, version='inventory-public-v1',
                        ranking_in_band=['higher_mapped_reward', 'earlier_attempt'])


GRAPH_POLICY = dict(POLICY, version='graph-public-v1', absolute_tie_band=0,
                    ranking_in_band=['fewest_total_conflicts','earlier_attempt'])


DCF_POLICY = dict(POLICY,version='dcf-public-v1',absolute_tie_band=0,
                  ranking_in_band=['lowest_printed_valuation_mave','earlier_attempt'])


IV_POLICY = dict(POLICY,version='iv-practice-v1',absolute_tie_band=0,
                 ranking_in_band=['lowest_full_precision_mean_practice_error','earlier_attempt'])


TDD_POLICY = dict(version="tdd-visible-v1", absolute_tie_band=0, ranking_in_band=["higher_visible_score","earlier_attempt"], retest="none; timing is continuous and exact score ties use attempt order")

def inventory_recheck(source, image, remaining):
    from inventory_fork import evaluate_inventory
    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
        return evaluate_inventory(source, Path(temp), image, remaining)


def validate_receipt(receipt):
    protocol = tuple(receipt[k] for k in ('metric','direction','budget','n_instances','n_seeds'))
    if protocol != ('oracle_normalized_auc70_final30','higher',120,12,20):
        raise ValueError('Unexpected public scoring protocol')
    for key in ('score','score_anytime','score_final'):
        if not 0 <= receipt[key] <= 1:
            raise ValueError('Invalid normalized score')
    if not math.isclose(receipt['score'], 0.7*receipt['score_anytime']+0.3*receipt['score_final'],
                        rel_tol=0, abs_tol=1e-10):
        raise ValueError('Inconsistent component scores')


def recheck(source, image, remaining):
    name = 'ma-rsi-recheck-' + uuid.uuid4().hex
    cmd = command('bbo', source.parent, source, Path(__file__))
    cmd[cmd.index('rsi-subset-bbo_noisy_continuous:public')] = image
    cmd[2:2] = ['--name',name]
    try:
        proc = subprocess.run(cmd,capture_output=True,text=True,timeout=remaining,check=True)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','rm','-f',name],capture_output=True)
        raise
    receipt = parse_selfcheck_output(proc.stdout)
    validate_receipt(receipt)
    return receipt


def finalize(run):
    # Lock an existing run-local file to serialize concurrent finalizations.
    with (run/'events.jsonl').open() as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        return select(run)


def select(run):
    meta, summary = read(run/'input/run.json'), read(run/'summary.json')
    inventory = meta['task']=='bbo_simopt_inventory'
    graph = meta['task']=='johnson1991_leighton_graph_coloring'
    dcf = meta['task']=='finscope_dcf_valuation'
    if dcf:
        import hashlib
        adapter = Path(__file__).with_name('dcf_fold_contract.py')
        if hashlib.sha256(adapter.read_bytes()).hexdigest()!=meta.get('fold_contract_sha256'):
            raise ValueError('DCF fold contract differs from the recorded run')
    iv = meta['task']=='device_iv_regime_extrapolation'
    tdd = meta['task']=='tddn_contraction_planning'
    if meta.get('group')=='formal_test':
        import hashlib
        from test_process import context
        path=run/'input/frozen_policy.json'
        context(meta['arm'],meta['revision'],path if path.exists() else None,meta.get('policy_sha256'))
        adapter=Path(__file__).with_name('iv_public.py' if iv else 'tdd_timecheck.py')
        if not (meta['split']=='test' and (iv or tdd) and meta['evaluator_sha256']==hashlib.sha256(adapter.read_bytes()).hexdigest()): raise ValueError('Invalid Test protocol')
    elif iv:
        import hashlib
        from test_policy import selector_context
        selector_context(meta['arm'],meta['revision'],run/'input/frozen_policy.json',meta['policy_sha256'])
        if (meta['split']!='test' or meta['group']!='iv_development_probe' or meta.get('selection_policy')!=IV_POLICY
                or hashlib.sha256(Path(__file__).with_name('iv_public.py').read_bytes()).hexdigest()!=meta['evaluator_sha256']):
            raise ValueError('IV probe protocol changed')
    policy = TDD_POLICY if tdd else IV_POLICY if iv else DCF_POLICY if dcf else GRAPH_POLICY if graph else INVENTORY_POLICY if inventory else POLICY
    if (dcf or graph or inventory) and (meta.get('group')!='module3_search' or meta.get('selection_policy')!=policy):
        raise ValueError('Expected an ordinary Inventory search with a preregistered policy')
    if (not tdd and not iv and not dcf and not graph and not inventory and meta['task']!='bbo_noisy_continuous') or summary['status']!='completed':
        raise ValueError('Final freeze requires a completed supported search')
    if meta.get('selection_policy',policy)!=policy:
        raise ValueError('Run specifies a different selection policy')
    limit = meta['effective_version_limit']
    if not (summary['target_versions']==summary['valid_versions']==len(summary['versions'])==limit):
        raise ValueError('Version count mismatch')
    events = rows(run/'events.jsonl')
    finished = [e for e in events if e['event']=='attempt_finished']
    ends = [e for e in events if e['event']=='run_finished']
    if (len(ends)!=1 or ends[0]['status']!='completed' or ends[0]['valid_versions']!=limit
            or len(finished)!=summary['attempts'] or len({e['label'] for e in finished})!=len(finished)):
        raise ValueError('Incomplete attempt ledger')
    entries, hashes = [], set()
    for event in finished:
        label = event['label']
        r, _, _ = evidence(run,label)
        if any(event.get(k)!=v for k,v in r.items()):
            raise ValueError('Ledger mismatch: '+label)
        if not r['valid']:
            if r['counted']: raise ValueError('Invalid version counted')
            continue
        receipt = r['selfcheck']
        if tdd:
            if r.get('task')!='tdd' or receipt['metric']!='negative_weighted_log_visible_cost': raise ValueError('Invalid TDD receipt')
        elif iv:
            if r.get('task')!='iv' or receipt['score']!=-receipt['mean_practice_error']:
                raise ValueError('Expected complete IV receipt')
        elif dcf:
            if r.get('task')!='dcf' or receipt['score']!=-receipt['valuation_mave']:
                raise ValueError('Expected verified DCF receipt')
        elif graph:
            if r.get('task')!='graph' or receipt['score']!=-receipt['total_conflicts']:
                raise ValueError('Expected complete Graph receipt')
        elif inventory:
            if r.get('task')!='inventory' or receipt['score_field']!='mapped_reward':
                raise ValueError('Expected verified Inventory receipt')
        else:
            validate_receipt(receipt)
        if r['counted'] != (r['solver_sha256'] not in hashes):
            raise ValueError('Incorrect duplicate accounting: '+label)
        hashes.add(r['solver_sha256'])
        if r['counted']:
            entries.append(dict(label=label,team=r['team'],metric=r['metric'],
                solver_sha256=r['solver_sha256'],config_sha256=r['config_sha256'],receipt=receipt))
    versions=[{k:v for k,v in entry.items() if k!='receipt'} for entry in entries]
    if versions!=summary['versions'] or not entries:
        raise ValueError('Summary differs from verified artifacts')
    ranked=sorted(entries,key=lambda v:-v['metric'])
    best=ranked[0]['metric']
    near=[v for v in ranked if best-v['metric']<=policy['absolute_tie_band']]
    image=meta['public_image']
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',image):
        raise ValueError('Expected the original image digest')
    basis=dict(policy=policy,policy_timing='before_search' if 'selection_policy' in meta else 'retrospective',
               task=meta['task'],seed=meta['seed'],revision=meta['revision'],image=image,
               ranking=ranked,contenders=[v['label'] for v in near])
    output=run/'public_selection.json'
    if output.exists():
        old=read(output)
        if old['basis']!=basis: raise ValueError('Frozen selection inputs changed')
    else:
        old=None
    repeats={}
    if len(near)>1 and not tdd:
        if old:
            repeats=old['rechecks']
            if set(repeats)!=set(basis['contenders']):raise ValueError('Missing cached recheck')
        else:
            deadline=time.monotonic()+meta['agent_seconds']-max(summary['elapsed_seconds'],ends[0]['elapsed_seconds'])
            for v in near:
                remaining=deadline-time.monotonic()
                if remaining<=0: raise TimeoutError('No official research time left for a public recheck')
                evaluate = inventory_recheck if inventory else recheck
                source=run/v['label']/'candidate_solver.py'
                if graph or dcf or iv:
                    from task_visible import evaluate_graph, evaluate_dcf, evaluate_iv
                    evaluate = evaluate_iv if iv else evaluate_dcf if dcf else evaluate_graph
                    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
                        repeats[v['label']]=evaluate(source,Path(temp),image,remaining)
                else:
                    repeats[v['label']]=evaluate(source,image,remaining)
    consistent=all(repeats[v['label']]==v['receipt'] for v in near if repeats)
    winner=None
    if consistent:
        selected=ranked[0] if tdd or iv or dcf or graph or inventory else min(near,key=lambda v:(-min(v['receipt']['score_anytime'],v['receipt']['score_final']),
                                        -v['metric'],int(v['label'][8:])))
        label=selected['label']
        winner=dict(label=label,public_score=selected['metric'],source=label+'/candidate_solver.py',
                    config=label+'/config.yaml',solver_sha256=selected['solver_sha256'],
                    config_sha256=selected['config_sha256'])
        if iv: winner['mean_practice_error']=selected['receipt']['mean_practice_error']
        if dcf: winner['valuation_mave']=selected['receipt']['valuation_mave']
        if graph: winner['total_conflicts']=selected['receipt']['total_conflicts']
    report=dict(basis=basis,rechecks=repeats,status='frozen' if consistent else 'recheck_disagreement',
                winner=winner,top_gap=best-ranked[1]['metric'] if len(ranked)>1 else None)
    if old:
        if report!=old: raise ValueError('Cached selection inconsistent')
    else:
        tmp=output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        os.replace(tmp,output)
    if (dcf or graph or inventory or meta.get('formal_train')) and consistent:
        from transfer_candidate import extract, fingerprint, trials, write_once
        records, configs = trials(run)
        write_once(run/'training_evidence.json', dict(source_task=meta['task'],source_run=run.name,
                   seed=meta['seed'],score_field='negative_valuation_mave' if dcf else 'negative_total_conflicts' if graph else 'mapped_reward' if inventory else 'oracle_normalized_auc70_final30',selection_sha256=fingerprint(report),
                   winner=winner['label'],trials=records))
        if meta.get('formal_train'):
            if iv or meta['split']!='train' or limit!=8:
                raise ValueError('Formal evidence requires an eight-version Train run')
            matches=extract(records,configs)
            write_once(run/'candidate_rules.json',dict(scope='formal_train_run',seed=meta['seed'],
                       source_task=meta['task'],selection_sha256=fingerprint(report),
                       status='pending' if matches else 'no_candidate',active_rules=[],candidates=matches))
    print(json.dumps(dict(status=report['status'],winner=winner,top_gap=report['top_gap'],
                          recheck_count=len(repeats)),ensure_ascii=False))
    return consistent


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    if not finalize(parser.parse_args().run.resolve()):raise SystemExit('Public recheck disagreement; winner unresolved')
    print('PUBLIC_SELECTION_OK')
