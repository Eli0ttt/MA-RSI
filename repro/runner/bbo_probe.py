"""Module 1: record one independent BBO run using the two fixed starting teams."""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'vendor/agent_engine'))
from selection import TDD_POLICY, IV_POLICY, POLICY, INVENTORY_POLICY, DCF_POLICY, GRAPH_POLICY, finalize
from local_observation import record
from task_runtime import execute, require_research_backend, validate_yaml
from task_visible import TDD_TASK, evaluate_tdd, command, static_gate, IV_TASK, evaluate_iv, GRAPH_TASK, evaluate_graph, DCF_TASK, evaluate_dcf
from continuous_visible import parse_selfcheck_output

TASK = ROOT / 'rsi_exam_tasks/train/bbo_noisy_continuous'
PARENTS = ('parallel_proposals', 'review_revision')
TAG = 'ma-rsi/bbo-public:66f5493'


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_check(source, folder):
    static_gate('bbo', source.read_text())
    cmd = command('bbo', TASK, source, Path(__file__))
    cmd[cmd.index('rsi-subset-bbo_noisy_continuous:public')] = os.environ['MA_RSI_PROBE_IMAGE']
    cmd[2:2] = ['--name', folder.parent.name.lower() + '-' + folder.name]
    result = subprocess.run(cmd, capture_output=True, text=True)
    (folder / 'selfcheck.stdout').write_text(result.stdout)
    (folder / 'selfcheck.stderr').write_text(result.stderr)
    if result.returncode:
        raise ValueError(f'Official selfcheck exited {result.returncode}: {result.stderr[-1000:]}')
    receipt = parse_selfcheck_output(result.stdout)
    if (receipt['metric'], receipt['direction'], receipt['n_instances'], receipt['n_seeds'],
        receipt['budget']) != ('oracle_normalized_auc70_final30', 'higher', 12, 20, 120):
        raise ValueError('BBO selfcheck protocol differs from the pinned task')
    if not all(math.isfinite(receipt[k]) for k in
               ('score', 'score_anytime', 'score_final', 'mean_final_latent_objective')):
        raise ValueError('Nonfinite BBO selfcheck result')
    return receipt


def trace_files(folder):
    files = {'config': 'config.yaml', 'source': 'candidate_solver.py', 'receipt': 'result.json',
             'nodes': 'nodes.jsonl', 'tools': 'tool_audit.jsonl', 'final_report': 'aggregator_response.txt',
             'stdout': 'selfcheck.stdout', 'stderr': 'selfcheck.stderr'}
    if (folder/'official.stdout').is_file(): files['official_selfcheck']='official.stdout'
    for report in folder.glob('agent_*.json'):
        files[report.stem] = report.name
    audit = folder / 'tool_audit.jsonl'
    if audit.exists():
        for line in audit.read_text().splitlines():
            event = json.loads(line)
            if event['tool'] == 'research_write_candidate' and event['success']:
                agent = event['agent']
                files[f'draft_{agent}'] = f'tool_workspace/{agent}/candidate.py'
    return {key: name for key, name in files.items() if (folder / name).is_file()}


def attempt_recorder(out, seed, image, inventory, task_root, history, versions, limit, started, seconds):
    """Share the attempt ledger and source-counting rules across full runs and forked runs."""
    if inventory:
        from inventory_fork import evaluate_inventory
    frozen = out / 'input'
    graph = task_root == GRAPH_TASK
    dcf = task_root == DCF_TASK
    tdd = task_root==TDD_TASK
    iv = task_root==IV_TASK
    task = 'tdd' if tdd else 'iv' if iv else 'dcf' if dcf else 'graph' if graph else 'inventory' if inventory else 'bbo'
    ledger = out / 'events.jsonl'

    def log(event, **values):
        with ledger.open('a') as stream:
            stream.write(json.dumps(dict(event=event, elapsed_seconds=time.monotonic()-started,
                                         **values), ensure_ascii=False) + '\n')

    def checkpoint(status, active=None):
        save(out / 'summary.json', dict(status=status, active_attempt=active, seed=seed,
             valid_versions=len(versions), target_versions=limit, attempts=len(history),
             elapsed_seconds=time.monotonic()-started, versions=versions))

    def attempt(team, parent=None, proposal=None, review_model=None):
        label = f'attempt_{len(history):03d}'
        folder = out / label
        folder.mkdir()
        config = folder / 'config.yaml'
        if proposal:
            config.write_text(yaml.safe_dump(proposal["candidate"],sort_keys=False))
        elif parent:
            cfg = yaml.safe_load((out / parent['label'] / 'config.yaml').read_text())
            if review_model:
                cfg['agents']['review']['model_id']=review_model
            else:
                cfg['agents']['writer']['model_id'] = 'openai:GLM-5.3-Flash'
            config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        else:
            shutil.copyfile(frozen / (team + '.yaml'), config)
        spec, _ = validate_yaml(config.read_text())
        row = dict(label=label, team=team, parent=parent['label'] if parent else None,
                   config_sha256=digest(config), valid=False, counted=False)
        if inventory or graph or dcf or iv or tdd: row['task']=task
        save(folder / 'history_index.json', history)
        log('attempt_started', **row, writer_model=spec.agents['writer'].model_id,
            history=[h['label'] for h in history], action=proposal['prediction']['action'] if proposal else ('review_model_change' if review_model else 'writer_model_change' if parent else 'initial_parent'))
        if review_model:
            log('prefix_edit',label=label,parent=parent['label'],candidate_sha256=digest(config),
                field='agents.review.model_id',before='openai:deepseek-v4-flash-s2',after=review_model)
        if proposal:
            log('proposed', label=label, **{k:v for k,v in proposal.items() if k!='candidate'}, candidate_sha256=digest(config))
        checkpoint('running', label)
        stage = 'generation'
        try:
            execute(config, task_root, task, folder, history)
            source = folder / 'candidate_solver.py'
            stage = 'trajectory_check'
            nodes = [json.loads(line) for line in (folder/'nodes.jsonl').read_text().splitlines()]
            ends = [r['node'] for r in nodes if r['event']=='node_end' and r['success']]
            edges = [(r['from_node'],r['to_node']) for r in nodes if r['event']=='handoff']
            expected = [(a,b) for a,targets in spec.topology.reports_to.items() for b in targets]
            if sorted(ends)!=sorted(spec.agents) or sorted(edges)!=sorted(expected):
                raise RuntimeError('Node trace does not cover the configured DAG')
            stage = 'public_selfcheck'
            if inventory or graph or dcf or iv or tdd:
                remaining=seconds-(time.monotonic()-started)
                if remaining<=0: raise TimeoutError('Official research budget exhausted')
                evaluate = evaluate_tdd if tdd else evaluate_iv if iv else evaluate_dcf if dcf else evaluate_graph if graph else evaluate_inventory
                row['selfcheck']=evaluate(source,folder,image,remaining)
            else:
                row['selfcheck'] = public_check(source, folder)
            row.update(valid=True, metric=row['selfcheck']['score'])
        except Exception as exc:
            row.update(failed_stage=stage, error=f'{type(exc).__name__}: {exc}')
        source = folder / 'candidate_solver.py'
        row['solver_sha256'] = digest(source) if source.is_file() else None
        if row['valid']:
            duplicate = next((v for v in versions if v['solver_sha256']==row['solver_sha256']), None)
            if duplicate:
                row['duplicate_of'] = duplicate['label']
            else:
                row['counted'] = True
                versions.append({k:row[k] for k in ('label','team','config_sha256','solver_sha256','metric')})
        save(folder / 'result.json', row)
        row['artifacts'] = trace_files(folder)
        log('attempt_finished', **row)
        if proposal:
            from next_candidate import assess
            log('prediction_assessed',label=label, **assess(folder,parent['label'],proposal,row))
        obs = record(out, label, 'live')
        history.append(dict(row, local_observation=obs))
        checkpoint('running')
        print(label, team, 'valid=', row['valid'], 'counted=', row['counted'],
              'score=', row.get('metric'), row.get('error', ''), flush=True)
        if (not row['valid'] and task in ('iv','tdd')
                and any(marker in row.get('error','').lower() for marker in
                        ('error code: 401','error code: 402','error code: 403','insufficient credits'))):
            raise RuntimeError('Model access failed; inspect the recorded attempt before resuming')
        return row['counted']

    return attempt, checkpoint, log


def run(out, seed, image, backend_version, search=False, inventory=False, search_versions=None, graph=False, dcf=False, iv=False, policy_path=None, formal_train=False, tdd=False, test_arm=None):
    if formal_train and (iv or not search or search_versions!=8):
        raise ValueError("Formal Train requires an eight-version Train search")
    if inventory:
        from inventory_fork import TASK as task_root
    else:
        task_root=TASK
    if dcf or graph:
        if not search or inventory or (dcf and graph): raise ValueError("Graph and DCF require ordinary search")
        task_root = DCF_TASK if dcf else GRAPH_TASK
    if test_arm:
        if test_arm not in ("transfer","control") or not search or search_versions!=8 or iv==tdd or formal_train or inventory or graph or dcf:
            raise ValueError("Invalid formal Test configuration")
        if (policy_path is not None)!=(test_arm=="transfer"): raise ValueError("Unexpected policy input")
        task_root=IV_TASK if iv else TDD_TASK
    elif iv:
        if inventory or graph or dcf or not search or search_versions!=3 or policy_path is None:
            raise ValueError('IV development probe requires three versions and a pinned policy')
        task_root=IV_TASK
    prefix = inventory and not search
    supported = (3, 5, 8) if inventory or graph or dcf or iv or tdd else (5, 8)
    if search_versions is not None and (not search or search_versions not in supported):
        raise ValueError('Unsupported search version limit for this task')
    limit = (search_versions or 5) if search else (4 if prefix else 3)
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / 'input'
    frozen.mkdir()
    for name in PARENTS:
        source = ROOT / 'repro/seeds/shared' / (name + '.yaml')
        validate_yaml(source.read_text(), {'openai:deepseek-v4-flash-s2'})
        shutil.copyfile(source, frozen / source.name)
    manifest = ROOT / 'rsi_exam_tasks/public_manifest.json'
    meta = tomllib.loads((task_root / 'task.toml').read_text())
    run_info = dict(task=task_root.name, split='train', group='inventory_shared_prefix' if prefix else ('module3_search' if search else 'module1_probe'), seed=seed,
                    revision=json.loads(manifest.read_text())['revision'], task_toml_sha256=digest(task_root/'task.toml'),
                    starter_sha256=digest(task_root/'environment/methods/main'/('forecaster.py' if dcf else 'solver.py')),
                    parents={n:digest(frozen/(n+'.yaml')) for n in PARENTS}, public_image=image,
                    backend_version=backend_version, models=os.environ['MODEL_POOL'].split(','),
                    meta_model=os.environ['META_MODEL'], effective_version_limit=limit,
                    agent_seconds=meta['agent']['timeout_sec'], hidden_calls=0)
    if inventory or graph or dcf or iv or tdd:
        shutil.copyfile(task_root/'instruction.md',frozen/'instruction.md')
    if dcf:
        run_info['fold_contract_sha256']=digest(Path(__file__).with_name('dcf_fold_contract.py'))
    if prefix:
        run_info.update(arm_cap=5,review_models=['openai:deepseek-v4-flash-s1','openai:GLM-5.3-Flash'],
                        parent_team='review_revision',attempt_limit_per_slot=2)
    if formal_train: run_info['formal_train']=True
    if test_arm:
        from test_process import context
        run_info.update(split="test",group="formal_test",arm=test_arm)
        if policy_path is not None:
            path=frozen/"frozen_policy.json"
            shutil.copyfile(policy_path,path)
            run_info["policy_sha256"]=digest(path)
            context(test_arm,run_info["revision"],path,run_info["policy_sha256"])
        run_info["evaluator_sha256"]=digest(Path(__file__).with_name("iv_public.py" if iv else "tdd_timecheck.py"))
    elif iv:
        from test_policy import selector_context
        policy_file=frozen/'frozen_policy.json'
        shutil.copyfile(policy_path,policy_file)
        policy_hash=digest(policy_file)
        selector_context('transfer',run_info['revision'],policy_file,policy_hash)
        run_info.update(split='test',group='iv_development_probe',arm='transfer',policy_sha256=policy_hash,
                        evaluator_sha256=digest(Path(__file__).with_name('iv_public.py')))
    if search: run_info['selection_policy']=TDD_POLICY if tdd else IV_POLICY if iv else DCF_POLICY if dcf else GRAPH_POLICY if graph else INVENTORY_POLICY if inventory else POLICY
    save(frozen / 'run.json', run_info)
    history = []
    versions = []
    started = time.monotonic()
    attempt, checkpoint, log = attempt_recorder(
        out, seed, image, inventory, task_root, history, versions, limit, started, run_info['agent_seconds'])
    # Execute both parents before retrying either. The retry limit is a probe cost control.
    missing = list(PARENTS)
    formal = search and limit == 8
    deadline = started + run_info['agent_seconds']
    rounds = 0
    while missing and (formal or rounds < 2) and time.monotonic() < deadline:
        missing = [team for team in missing if not attempt(team)]
        rounds += 1
    if prefix and not missing:
        parent=next(v for v in versions if v['team']=='review_revision')
        for model in run_info['review_models']:
            if not any(attempt('review_revision',parent,review_model=model) for _ in range(2)):
                break
    elif search and not missing:
        from next_candidate import plan
        failures = 0
        while len(versions)<limit and (formal or failures<2) and time.monotonic()<deadline:
            try:
                proposal=plan(out)
            except Exception as exc:
                log('proposal_failed',error_type=type(exc).__name__,detail=str(exc)[:400])
                failures+=1
                continue
            parent=next(r for r in history if r['label']==proposal['parent'])
            failures=0 if attempt(parent['team'],parent,proposal) else failures+1
    elif not missing:
        best = max(v['metric'] for v in versions)
        tied = [v for v in versions if v['metric'] == best]
        parent = random.Random(seed).choice(tied)
        for _ in range(2):
            if attempt(parent['team'], parent):
                break
    if prefix: save(out/'prefix_history.json',history)
    status = 'completed' if len(versions)==limit else 'partial'
    checkpoint(status)
    log('run_finished', status=status, valid_versions=len(versions))
    if search and status=='completed':
        return finalize(out)
    return status == 'completed'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--formal-train',action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    images = parser.add_mutually_exclusive_group()
    images.add_argument('--iv-image')
    parser.add_argument('--policy',type=Path)
    images.add_argument('--dcf-image',help='Qualified DCF image digest')
    images.add_argument('--graph-image',help='Immutable image ID from the qualified Graph starter')
    parser.add_argument('--inventory',action='store_true')
    parser.add_argument('--search',action='store_true')
    parser.add_argument('--search-versions', type=int, choices=(3, 5, 8))
    args = parser.parse_args()
    if args.search_versions and not args.search:
        parser.error('--search-versions requires --search')
    if args.inventory and not args.search:
        parser.error('Ordinary Inventory search requires --search')
    backend = require_research_backend()
    tag = TAG
    if args.inventory:
        manifest = json.loads((ROOT/'rsi_exam_tasks/public_manifest.json').read_text())
        tag = 'ma-rsi/inventory-public:' + manifest['revision'][:7]
    pinned = args.graph_image or args.dcf_image or args.iv_image
    if pinned:
        import re
        if not re.fullmatch(r'sha256:[0-9a-f]{64}',pinned) or args.inventory or not args.search:
            parser.error('Search requires a single qualified image digest')
        tag = pinned
    if args.formal_train and os.environ.get('MA_RSI_TRAIN_IMAGE'):
        tag=os.environ['MA_RSI_TRAIN_IMAGE']
    image = subprocess.check_output(['docker','image','inspect','--format','{{.Id}}', tag], text=True).strip()
    os.environ['MA_RSI_PROBE_IMAGE'] = image
    sys.exit(0 if run(args.output, args.seed, image, backend, args.search, inventory=args.inventory, graph=bool(args.graph_image), dcf=bool(args.dcf_image), iv=bool(args.iv_image), policy_path=args.policy, formal_train=args.formal_train, search_versions=args.search_versions) else 1)
