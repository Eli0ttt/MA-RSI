#!/usr/bin/env python3
"""Public-only evaluation of a task-specific candidate in its official image.

This script never opens tests/ or heldout/ and never modifies the task checkout.
"""
from __future__ import annotations
import ast
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

NAMES = {
    'tdd': 'tddn_contraction_planning', 'iv': 'device_iv_regime_extrapolation',
    'bbo': 'bbo_noisy_continuous', 'inventory': 'bbo_simopt_inventory',
    'graph': 'johnson1991_leighton_graph_coloring',
    'cxr': 'cxr_ood_triage_policy', 'game2048': 'game2048_policy_search',
}
ALLOWED = {'tdd': set(), 'iv': {'numpy','scipy','devsim'}, 'bbo': {'numpy'},
           'inventory': {'numpy'}, 'graph': {'numpy','gc_lib'}, 'cxr': set(),
           'game2048': set()}
CAPS = {'tdd': (8,'16g'), 'iv': (4,'1g'), 'bbo': (1,'12g'),
        'inventory': (2,'12g'), 'graph': (2,'12g'), 'cxr': (2,'256m'), 'game2048': (4,'12g')}
ENTRY = {'game2048': 'policy.py'}
from core.paths import TASKS as ROOT, TMP
GAME2048_TASK = ROOT / 'train' / NAMES['game2048']
CXR_TASK = ROOT / 'train' / NAMES['cxr']


def static_gate(task, source):
    tree=ast.parse(source)
    classes=[x for x in tree.body if isinstance(x,ast.ClassDef)]
    funcs=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))]
    if task in ('bbo','inventory'):
        optimizer=next((x for x in classes if x.name=='Optimizer'),None)
        if optimizer is None: raise ValueError('Optimizer class missing')
        found={x.name:x for x in optimizer.body if isinstance(x,ast.FunctionDef)}
        for fn,required in {'__init__':['self','dim','lower','upper','budget','seed','rng'],
                            'ask':['self','n'],'tell':['self','X','y']}.items():
            if fn not in found or [x.arg for x in found[fn].args.args][:len(required)] != required:
                raise ValueError(f'Optimizer.{fn} signature missing or wrong')
    else:
        name, required = {
            'tdd': ('select_edge', ['observation']), 'iv': ('predict', ['record']),
            'graph': ('solve', ['data']), 'cxr': ('triage', ['cases','resources','seed']),
            'game2048': ('choose_move', ['board']),
        }[task]
        fn=next((x for x in funcs if x.name==name),None)
        if not isinstance(fn, ast.FunctionDef) or [x.arg for x in fn.args.args][:len(required)] != required:
            raise ValueError(f'{name}{tuple(required)} entrypoint missing')
        if task in ('game2048','cxr') and (
                len(fn.args.args) != len(required) or fn.args.posonlyargs or fn.args.vararg
                or fn.args.kwonlyargs or fn.args.kwarg):
            raise ValueError(f'Expected exactly {name}{tuple(required)}')
    if task=='inventory':
        for node in ast.walk(tree):
            if (isinstance(node,ast.Attribute) and node.attr in ('erf','math') and
                isinstance(node.value,ast.Name) and node.value.id in ('np','numpy')):
                raise ValueError('NumPy 2.2.6 has no np.erf/np.math; use stdlib math.erf or a tested approximation')
    forbidden = set()
    if task in ('game2048','cxr'):
        forbidden = {'os','subprocess','pathlib','socket','inspect','importlib','sys',
                     'ctypes','multiprocessing','builtins','io','urllib','http','signal'}
    if task == 'game2048':
        forbidden |= {'time','datetime','random','secrets','threading','concurrent','asyncio'}
        if len(source.encode()) > 10_000_000:
            raise ValueError('policy.py exceeds official 10 MB cap')
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        if isinstance(node, ast.ImportFrom):
            if forbidden and node.level:
                raise ValueError('The candidate must be a standalone Python file')
            names = [node.module or '']
        for name in names:
            head = name.split('.')[0]
            if head in forbidden or (head and head not in sys.stdlib_module_names and head not in ALLOWED[task]):
                raise ValueError(f'forbidden import {name}')
        if forbidden and isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {'open','__import__','eval','exec','compile'}:
                raise ValueError(f'forbidden call {node.func.id}')


# Add the sealed per-move limit around the official public game callback.
GAME2048_CHECK = """
import signal
import selfcheck

evaluate = selfcheck.evaluate

def move_timeout(*_):
    raise TimeoutError("policy exceeded the official per-move limit")

def limited_evaluate(policy, suite):
    import evaluate as harness
    load_policy = harness.load_policy
    def load(path):
        module = load_policy(path)
        choose = module.choose_move
        def limited(board):
            signal.setitimer(signal.ITIMER_REAL, 5)
            try:
                return choose(board)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        module.choose_move = limited
        return module
    signal.signal(signal.SIGALRM, move_timeout)
    harness.load_policy = load
    return evaluate(policy, suite)

selfcheck.evaluate = limited_evaluate
selfcheck.main()
"""

# Validate the original return before the official public scorer clips risks.
CXR_CHECK = """
import math
import selfcheck

triage = selfcheck.triage

def validated(cases, resources, seed):
    expected = {case["study_uid"] for case in cases}
    rows = triage(cases, resources, seed)
    if not isinstance(rows, list) or len(rows) != len(cases):
        raise ValueError("Expected one prediction per study")
    seen = set()
    for row in rows:
        uid, risk = row["study_uid"], row["risk"]
        if uid not in expected or uid in seen or type(risk) not in (int, float) or not math.isfinite(risk) or not 0 <= risk <= 1:
            raise ValueError("Invalid study UID or risk")
        seen.add(uid)
    return rows

selfcheck.triage = validated
selfcheck.main()
"""


BBO_CHECK = """
import sys
import selfcheck

original = selfcheck._score

def score(candidate, floor):
    aggregate = original(candidate, floor)
    data = selfcheck.DATA
    cases = data["instances"]
    try:
        values = {}
        for index, case in enumerate(cases):
            selfcheck.DATA = dict(data, instances=[case])
            values[case["name"]] = original(candidate[index:index+1], floor[index:index+1])["score"]
    finally:
        selfcheck.DATA = data
    return dict(aggregate, by_case=values)

selfcheck._score = score
sys.argv.append("--json")
selfcheck.main()
"""

INVENTORY_CHECK = """
import json
import sys
import selfcheck

run_once = selfcheck.run
reported = set()

def run(instance, seed, budget):
    case = instance["case_id"]
    if case not in reported:
        reported.add(case)
        print("INVENTORY_CASE_START " + case, file=sys.stderr, flush=True)
    return run_once(instance, seed, budget)

selfcheck.run = run
original = selfcheck.score_minimization_traces

def score(decision, anchors, here):
    result = original(decision, anchors, here)
    print("BY_CASE " + json.dumps(result["reward_per_inst"], allow_nan=False))
    return result

selfcheck.score_minimization_traces = score
selfcheck.main()
"""


def command(task, source, image):
    cpus, memory = CAPS[task]
    cmd = ['docker','run','--rm','--network','none','--read-only',
           '--tmpfs','/tmp:rw,nosuid,size=1g','--cpus',str(cpus),
           '--memory',memory,'--pids-limit','512','-e','PYTHONDONTWRITEBYTECODE=1',
           '--mount',f'type=bind,src={source.resolve()},dst=/app/methods/main/{ENTRY.get(task,"solver.py")},readonly']
    if task == 'inventory':
        cmd += ['-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','-e','MKL_NUM_THREADS=1']
    if task == 'game2048':
        # The official selfcheck writes visible_result.json under /app.
        cmd.remove('--read-only')
    cmd += [image, 'python']
    wrappers={'game2048':GAME2048_CHECK,'cxr':CXR_CHECK,'bbo':BBO_CHECK,'inventory':INVENTORY_CHECK}
    return cmd + (['-c',wrappers[task]] if task in wrappers else ['/app/selfcheck.py'])


GRAPH_TASK = ROOT / 'train' / NAMES['graph']
IV_TASK = GRAPH_TASK.parents[1]/'test'/NAMES['iv']


def iv_receipt(text):
    import math
    from core.evaluation.device_iv import timing
    data=json.loads(text)
    rows=data['devices']
    ids=[d['id'] for d in json.loads((IV_TASK/'environment/data/practice/instances.json').read_text())['instances']]
    if [r['device'] for r in rows]!=ids or len(ids)!=24:
        raise ValueError('Incomplete practice lot')
    failed=[]
    for row in rows:
        wall=row['seconds']
        if (not math.isfinite(wall) or wall<0 or timing(wall)!=row['budget_status']
                or not 0<=row['error']<=6):
            raise ValueError('Invalid device receipt')
        if row['status']!='ok' or row['exit_code']!=0 or wall>195:
            failed.append((row['device'],row['status']))
    if failed or data['valid'] is not True:
        raise ValueError(f'Invalid practice devices: {failed}')
    mean=math.fsum(r['error'] for r in rows)/len(rows)
    if mean!=data['mean_practice_error'] or -mean!=data['score']:
        raise ValueError('Inconsistent practice mean')
    return dict(mean_practice_error=mean,score=-mean,per_device={r['device']:r['error'] for r in rows})


def evaluate_iv(source,work,image,seconds):
    import time
    deadline=time.monotonic()+seconds
    receipt=iv_receipt(checked_output('iv',IV_TASK,source,work,image,seconds))
    remaining=deadline-time.monotonic()
    if remaining<=0: raise TimeoutError('No time for official public selfcheck')
    output=checked_output('iv',IV_TASK,source,work,image,remaining,official_iv=True)
    verify_iv_selfcheck(output,receipt)
    return receipt


def verify_iv_selfcheck(text,receipt):
    rows=re.findall(r'^(\S+): error=(\d+\.\d{4}) log10-decades\s+[\d.]+s(?:  \[over 180s budget!\])?$',text,re.M)
    means=re.findall(r'^mean practice error: (\d+\.\d{4})$',text,re.M)
    values=[float(v) for _,v in rows]
    if ([k for k,_ in rows]!=list(receipt['per_device']) or len(means)!=1 or
            any(v>6 for v in values) or abs(sum(values)/24-float(means[0]))>0.000101
            or any(abs(float(value)-receipt['per_device'][key])>0.000051 for key,value in rows)
            or abs(float(means[0])-receipt['mean_practice_error'])>0.000051):
        raise ValueError('Incomplete official Device I–V practice selfcheck')


def checked_output(task, root, source, work, image, seconds, official_iv=False, name=None):
    import uuid
    official_starter = root / 'environment/methods/main' / ENTRY.get(task, 'solver.py')
    if task != 'game2048' or source != official_starter:
        static_gate(task, source.read_text())
    cmd = command(task, source, image)
    if task=='iv':
        cmd[cmd.index('python')]='python3'
        if not official_iv:
            adapter=Path(__file__).resolve().with_name('device_iv.py')
            cmd[2:2]=['--mount',f'type=bind,src={adapter},dst=/runner/device_iv.py,readonly']
            cmd[-1:]=['/runner/device_iv.py','--solver','/app/methods/main']
    if task=='tdd':
        wrapper=Path(__file__).with_name('tdd_limits.py')
        cmd[2:2]=['--mount',f'type=bind,src={wrapper},dst=/runner/tdd_limits.py,readonly']
        cmd[-1]='/runner/tdd_limits.py'
    name = name or 'ma-rsi-'+task+'-'+uuid.uuid4().hex
    cmd[2:2] = ['--name',name]
    if label := os.environ.get('MA_RSI_DOCKER_LABEL'):
        cmd[2:2] = ['--label','ma-rsi-run='+label]
    import time
    from core.runtime.settings import inventory_check_timeout

    if task == 'inventory':
        seconds = min(seconds, inventory_check_timeout())
    prefix = 'official' if official_iv else 'selfcheck'
    deadline = time.monotonic() + seconds
    started = time.monotonic()
    if task == 'inventory':
        print(f'public_check_start task={task} attempt={work.name} timeout_s={seconds:.0f}', flush=True)
    stderr_path = work/(prefix+'.stderr')
    with (work/(prefix+'.stdout')).open('w') as stdout, stderr_path.open('w') as stderr:
        with subprocess.Popen(cmd, stdout=stdout, stderr=stderr, text=True) as process:
            try:
                while True:
                    remaining = deadline-time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f'{task} public evaluation exceeded {seconds:.0f}s')
                    try:
                        process.wait(timeout=min(30,remaining))
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() < deadline:
                            detail = ''
                            if task == 'inventory':
                                with stderr_path.open('rb') as progress:
                                    progress.seek(max(0,stderr_path.stat().st_size-8192))
                                    cases = [line for line in progress.read().decode(errors='replace').splitlines()
                                             if line.startswith('INVENTORY_CASE_START ')]
                                if cases:
                                    detail = ' '+cases[-1]
                            print(f'public_check_running task={task} attempt={work.name} '
                                  f'elapsed_s={time.monotonic()-started:.0f} '
                                  f'remaining_s={deadline-time.monotonic():.0f}{detail}', flush=True)
            except (TimeoutError, KeyboardInterrupt):
                try:
                    subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                process.kill()
                raise
    output = (work/(prefix+'.stdout')).read_text(errors='replace')
    error = (work/(prefix+'.stderr')).read_text(errors='replace')
    if process.returncode:
        raise RuntimeError(f'Official {task} selfcheck exited {process.returncode}: {error[-1200:]}')
    return output


def graph_receipt(text):
    data = json.loads((GRAPH_TASK/'environment/data/visible.json').read_text())
    expected = [(g['name'], g['target_k']) for g in data['instances']]
    rows = re.findall(r'^\s*(\S+)\s+(\d+)\s+[\d.]+s\s+conflicts=\s*(\d+)\s*$', text, re.M)
    if [(name,int(k)) for name,k,_ in rows] != expected:
        killed=re.findall(r'^\s*(\S+)\s+\d+\s+[\d.]+s\s+\*+ KILLED',text,re.M)
        if killed:
            raise ValueError('Public instance exceeded evaluator time limit: '+', '.join(killed))
        raise ValueError('Missing, invalid or unexpected visible graph')
    counts = {name:int(n) for name,_,n in rows}
    total = sum(counts.values())
    summary = re.findall(r'total conflicts over\s+(\d+)/(\d+) solved graph\(s\)\s*=\s*(\d+)',text)
    if len(summary)!=1 or tuple(map(int,summary[0]))!=(len(expected),len(expected),total):
        raise ValueError('Graph total differs from individual cases')
    return dict(total_conflicts=total,per_graph=counts,direction='lower',score=-total)


def evaluate_graph(source, work, image, seconds, name=None):
    return graph_receipt(checked_output('graph',GRAPH_TASK,source,work,image,seconds,name=name))



def game2048_receipt(text):
    report = json.loads(text)
    seeds = json.loads((GAME2048_TASK/'environment/visible_seeds.json').read_text())['seeds']
    games = report['instances']
    scores = [g['score'] for g in games]
    if ([g['seed'] for g in games] != seeds or report['valid_fraction'] != 1
            or any(g['error'] is not None or type(g['score']) is not int or g['score'] < 0 for g in games)
            or report['cpu_budget_per_game'] != 225
            or not 0 <= report['cpu_seconds'] <= len(seeds) * 225
            or report['mean_score'] != math.fsum(scores) / len(seeds)):
        raise ValueError('Incomplete or invalid official 2048 selfcheck')
    return dict(score=report['mean_score'], metric='mean_game_score',
                per_seed={str(game['seed']): game['score'] for game in games})


def cxr_receipt(text):
    data = CXR_TASK/'environment/data/grade.jsonl'
    expected = {}
    with data.open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                site = str(row['site_id'])
                n, critical = expected.get(site, (0, 0))
                expected[site] = (n+1, critical+int(row['gold_critical']))
    rows = re.findall(r'^\s*(\S+)\s+(\d+)\s+(\d+)\s+(\d+\.\d{3})\s+(\d+\.\d{3})[ \t]*$', text, re.M)
    score = re.findall(r'^triage_utility_pct \(visible\) = (\d+\.\d{3})$', text, re.M)
    if (len(rows) != len(expected) or {s: (int(n), int(c)) for s,n,c,*_ in rows} != expected
            or len(score) != 1 or not 0 <= float(score[0]) <= 100
            or any(not 0 <= float(v) <= 1 for row in rows for v in row[3:])):
        raise ValueError('Incomplete or invalid official CXR selfcheck')
    return dict(score=float(score[0]), metric='triage_utility_pct',
                per_site={s: dict(sensitivity=float(sens), brier=float(brier))
                          for s,_,_,sens,brier in rows})


def evaluate_game2048(source, work, image, seconds, name=None):
    return game2048_receipt(checked_output('game2048', GAME2048_TASK, source, work, image, seconds, name=name))


def evaluate_cxr(source, work, image, seconds, name=None):
    return cxr_receipt(checked_output('cxr', CXR_TASK, source, work, image, min(seconds, 1800), name=name))


TDD_TASK = IV_TASK.parent/NAMES['tdd']

def tdd_receipt(text):
    import math
    report=json.loads(text)
    cases=report['cases']
    expected=json.loads((TDD_TASK/'environment/data/visible_cases.json').read_text())
    if ([r['case_id'] for r in cases]!=[r['case_id'] for r in expected] or not cases
            or report['correct'] is not True or report['cases_passed']!=len(cases)
            or report['cases_total']!=len(cases)):
        raise ValueError('Incomplete TDD visible suite')
    logs=[]
    for r in cases:
        peak,seconds=r['peak_tdd_nodes'],r['contraction_time_seconds']
        if (r['correct'] is not True or not 0 <= r['planning_time_seconds'] <= 30
                or not all(math.isfinite(x) and x>0 for x in (peak,seconds))):
            raise ValueError('Invalid TDD case '+r['case_id'])
        logs.append(-.75*math.log(peak)-.25*math.log(seconds))
    return dict(score=sum(logs)/len(logs),cases=cases,metric='negative_weighted_log_visible_cost')

def evaluate_tdd(source,work,image,seconds):
    return tdd_receipt(checked_output('tdd',TDD_TASK,source,work,image,seconds))
