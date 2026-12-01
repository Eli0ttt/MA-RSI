#!/usr/bin/env python3
"""Public-only evaluation of a task-specific candidate in its official image.

This script never opens tests/ or heldout/ and never modifies the task checkout.
"""
from __future__ import annotations
import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

NAMES = {'tdd':'tddn_contraction_planning','iv':'device_iv_regime_extrapolation','bbo':'bbo_noisy_continuous', 'inventory':'bbo_simopt_inventory',
         'graph':'johnson1991_leighton_graph_coloring',
         'qec':'qec_decoder_arena', 'cxr':'cxr_ood_triage_policy',
         'game2048':'game2048_policy_search', 'dcf':'finscope_dcf_valuation'}
ALLOWED = {'tdd':set(),'iv':{'numpy','scipy','devsim'},'bbo':{'numpy'}, 'inventory':{'numpy'}, 'graph':{'numpy','gc_lib'},
           'qec':{'numpy','scipy','stim','pymatching'}, 'cxr':set(),
           'game2048':{'game2048'}, 'dcf':{'numpy'}}
CAPS = {'tdd':(8,'16g',None),'iv':(4,'1g',None),'bbo':(1,'12g',None), 'inventory':(2,'12g',None), 'graph':(2,'12g',None),
        'qec':(8,'16g',1000), 'cxr':(2,'512m',1800),
        'game2048':(4,'12g',1950), 'dcf':(2,'512m',1800)}
ENTRY = {'game2048':'policy.py','dcf':'forecaster.py'}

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
        name={'tdd':'select_edge','iv':'predict','graph':'solve','qec':'decode','cxr':'triage',
              'game2048':'choose_move','dcf':'solve'}[task]
        fn=next((x for x in funcs if x.name==name),None)
        required={'tdd':['observation'],'iv':['record'],'graph':['data'],'qec':['setting','dets'],
                  'cxr':['cases','resources','seed'], 'game2048':['board'],
                  'dcf':['problem']}[task]
        if fn is None or [x.arg for x in fn.args.args][:len(required)] != required:
            raise ValueError(f'{name}{tuple(required)} entrypoint missing')
    if task=='inventory':
        for node in ast.walk(tree):
            if (isinstance(node,ast.Attribute) and node.attr in ('erf','math') and
                isinstance(node.value,ast.Name) and node.value.id in ('np','numpy')):
                raise ValueError('NumPy 2.2.6 has no np.erf/np.math; use stdlib math.erf or a tested approximation')
    for node in ast.walk(tree):
        names=[]
        if isinstance(node,ast.Import): names=[a.name for a in node.names]
        if isinstance(node,ast.ImportFrom): names=[node.module or '']
        for name in names:
            head=name.split('.')[0]
            if head and head not in sys.stdlib_module_names and head not in ALLOWED[task]:
                raise ValueError(f'forbidden import {name}')
    if task=='game2048':
        if len(source.encode())>10_000_000: raise ValueError('policy.py exceeds official 10 MB cap')
        forbidden={'os','subprocess','time','datetime','random','secrets','pathlib','socket','inspect','importlib','sys'}
        for node in ast.walk(tree):
            if isinstance(node,ast.Import) and any(a.name.split('.')[0] in forbidden for a in node.names):
                raise ValueError('2048 policy uses a forbidden runtime facility')
            if isinstance(node,ast.ImportFrom) and (node.module or '').split('.')[0] in forbidden:
                raise ValueError('2048 policy uses a forbidden runtime facility')

def command(task, root, solver, runner, setting=None):
    cpus,mem,_=CAPS[task]
    image=f'rsi-subset-{NAMES[task]}:public'
    cmd=['docker','run','--rm','--network','none','--read-only',
         '--tmpfs','/tmp:rw,nosuid,size=1g','--cpus',str(cpus),
         '--memory',mem,'--pids-limit','512','-e','PYTHONDONTWRITEBYTECODE=1',
         '--mount',f'type=bind,src={solver.resolve()},dst=/app/methods/main/{ENTRY.get(task,"solver.py")},readonly']
    if task=='game2048':
        # Its official selfcheck writes visible_result.json beside itself.
        cmd.remove('--read-only')
    if task=='qec':
        cmd += ['--mount',f'type=bind,src={runner.resolve()},dst=/runner/qec_public_runner.py,readonly']
    cmd += [image,'python']
    if task=='qec': cmd += ['/runner/qec_public_runner.py',setting]
    elif task=='dcf': cmd += ['/app/fit_calibration.py','/app/methods/main']
    elif task=='bbo': cmd += ['/app/selfcheck.py','--json']
    else: cmd += ['/app/selfcheck.py']
    return cmd

GRAPH_TASK = Path(__file__).resolve().parents[2]/'rsi_exam_tasks/train'/NAMES['graph']


DCF_TASK = GRAPH_TASK.parent/NAMES['dcf']


def dcf_receipt(text):
    folds = re.findall(r'^leave-one-out: fit on ~(\d+) calibration names each fold '
                       r'\(grading fits on all (\d+)\), checked out-of-sample on all (\d+) names$',text,re.M)
    if folds!=[('59','60','60')] or 'WARNING:' in text or 'INVALID drivers' in text:
        raise ValueError('Incomplete or invalid DCF leave-one-out calibration')
    median = re.findall(r'^  median abs valuation error \(out-of-sample, visible\): (\d+\.\d{4})  \(lower is better\)$',text,re.M)
    tails = re.findall(r'^  mean: (\d+\.\d{4})   worst: (\d+\.\d{4})$',text,re.M)
    if len(median)!=1 or len(tails)!=1:
        raise ValueError('Expected one complete DCF score summary')
    m = float(median[0])
    mean,worst = map(float,tails[0])
    if not (max(m,mean)<=worst<=2):
        raise ValueError('Inconsistent capped DCF errors')
    return dict(valuation_mave=m,mean_error=mean,worst_error=worst,n_names=60,direction='lower',score=-m)


def evaluate_dcf(source,work,image,seconds):
    return dcf_receipt(checked_output('dcf',DCF_TASK,source,work,image,seconds))


IV_TASK = GRAPH_TASK.parents[1]/'test'/NAMES['iv']


def iv_receipt(text):
    import math
    from iv_public import timing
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
            any(v>6 for v in values) or abs(sum(values)/24-float(means[0]))>0.000101):
        raise ValueError('Incomplete official Device I–V practice selfcheck')


def checked_output(task, root, source, work, image, seconds, official_iv=False):
    import uuid
    static_gate(task, source.read_text())
    cmd = command(task,root,source,Path(__file__))
    if task=='iv':
        cmd[cmd.index('python')]='python3'
        if not official_iv:
            adapter=Path(__file__).resolve().with_name('iv_public.py')
            cmd[2:2]=['--mount',f'type=bind,src={adapter},dst=/runner/iv_public.py,readonly']
            cmd[-1:]=['/runner/iv_public.py','--solver','/app/methods/main']
    if task=='tdd':
        wrapper=Path(__file__).with_name('tdd_timecheck.py')
        cmd[2:2]=['--mount',f'type=bind,src={wrapper},dst=/runner/tdd_timecheck.py,readonly']
        cmd[-1]='/runner/tdd_timecheck.py'
    if task=='dcf':
        adapter=Path(__file__).resolve().with_name('dcf_fold_contract.py')
        cmd[2:2]=['--mount',f'type=bind,src={adapter},dst=/runner/forecaster.py,readonly']
        cmd[-1]='/runner'
    cmd[cmd.index(f'rsi-subset-{NAMES[task]}:public')] = image
    name = 'ma-rsi-'+task+'-'+uuid.uuid4().hex
    cmd[2:2] = ['--name',name]
    try:
        result = subprocess.run(cmd,capture_output=True,text=True,timeout=seconds)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','rm','-f',name],capture_output=True)
        raise
    prefix='official' if official_iv else 'selfcheck'
    (work/(prefix+'.stdout')).write_text(result.stdout)
    (work/(prefix+'.stderr')).write_text(result.stderr)
    if result.returncode:
        raise RuntimeError(f'Official {task} selfcheck exited {result.returncode}: {result.stderr[-1200:]}')
    return result.stdout


def graph_receipt(text):
    data = json.loads((GRAPH_TASK/'environment/data/visible.json').read_text())
    expected = [(g['name'], g['target_k']) for g in data['instances']]
    rows = re.findall(r'^\s*(\S+)\s+(\d+)\s+[\d.]+s\s+conflicts=\s*(\d+)\s*$', text, re.M)
    if [(name,int(k)) for name,k,_ in rows] != expected:
        raise ValueError('Missing, invalid or unexpected visible graph')
    counts = {name:int(n) for name,_,n in rows}
    total = sum(counts.values())
    summary = re.findall(r'total conflicts over\s+(\d+)/(\d+) solved graph\(s\)\s*=\s*(\d+)',text)
    if len(summary)!=1 or tuple(map(int,summary[0]))!=(len(expected),len(expected),total):
        raise ValueError('Graph total differs from individual cases')
    return dict(total_conflicts=total,per_graph=counts,direction='lower',score=-total)


def evaluate_graph(source, work, image, seconds):
    return graph_receipt(checked_output('graph',GRAPH_TASK,source,work,image,seconds))


def evaluate(task,root,solver,output_dir=None):
    static_gate(task,solver.read_text(encoding='utf-8'))
    image=f'rsi-subset-{NAMES[task]}:public'
    subprocess.run(['docker','image','inspect',image],check=True,stdout=subprocess.DEVNULL)
    if task=='bbo':
        from continuous_visible import evaluate_solver, CandidateSelfcheckError
        result=evaluate_solver(solver.read_text(),output_dir,image)
        if not result.get('contract_valid'):raise CandidateSelfcheckError(result.get('contract_issue','contract invalid'))
        trace_path=output_dir/'public_trace.json'
        trace=json.loads(trace_path.read_text()) if trace_path.is_file() else []
        components={f"case_{r['instance']}_seed_{r['seed_index']}":-float(r['latent_best_20_60_120'][-1])
                    for r in trace if r.get('latent_best_20_60_120')}
        return {'valid':True,'task':task,'metric':float(result['score']),
                'metric_direction':'higher','components':components, 'stdout_tail':str(result)[-1600:]}
    _,_,limit=CAPS[task]
    runner=Path(__file__).with_name('qec_public_runner.py')
    if task=='qec':
        rows=[]
        for name in ('color_d5','color_d5_Z','color_d7','color_d9'):
            meta=json.loads((root/'environment'/'settings_visible'/name/'meta.json').read_text())
            budget=float(meta['decode_budget_sec'])
            try:
                proc=subprocess.run(command(task,root,solver,runner,name),capture_output=True,text=True,timeout=budget+90)
                if proc.returncode: raise ValueError(proc.stderr[-1800:])
                rows.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            except (subprocess.TimeoutExpired,ValueError,IndexError,KeyError,json.JSONDecodeError) as exc:
                rows.append({'setting':name,'score':0.0,'error':str(exc)[-1000:]})
        return {'valid':len(rows)==4 and all(not x.get('error') for x in rows),
                'task':task,'metric':sum(x['score'] for x in rows)/len(rows),
                'metric_direction':'higher','settings':rows}
    proc=subprocess.run(command(task,root,solver,runner),capture_output=True,text=True,timeout=limit)
    if proc.returncode:
        raise ValueError(f'official visible selfcheck exit={proc.returncode}: {proc.stderr[-1800:]}')
    text=proc.stdout
    if task=='inventory':
        found=re.search(r'visible raw_metric\s*=\s*([\d.eE+-]+); mapped reward\s*=\s*([\d.eE+-]+)',text)
        if not found:raise ValueError(f'official score missing: {text[-1000:]}')
        return {'valid':True,'task':task,'raw_metric':float(found[1]),'metric':float(found[2]),
                'metric_direction':'higher','stdout_tail':text[-1600:]}
    if task=='cxr':
        probe=r'''import json,math,sys
sys.path.insert(0,'/app/methods/main')
from solver import triage
from pathlib import Path
root=Path('/app/data')
def rows(name):return [json.loads(x) for x in (root/name).read_text().splitlines() if x.strip()]
grade=rows('grade.jsonl');cases=[{k:v for k,v in c.items() if not k.startswith('gold_')} for c in grade]
resources={'budget':.20,'labels':['Effusion','Cardiomegaly','Edema','Pneumonia','Consolidation','Atelectasis','Pneumothorax','Mass'], 'calibration':rows('calibration.jsonl'),'sites':sorted({c['site_id'] for c in grade}),'n_bins':15}
found=triage(cases,resources,0)
assert isinstance(found,list) and len(found)==len(cases)
ids=[p['study_uid'] for p in found]
assert len(set(ids))==len(ids) and set(ids)=={c['study_uid'] for c in cases}
assert all(isinstance(p['risk'],(int,float)) and math.isfinite(p['risk']) and 0<=p['risk']<=1 for p in found)
print('CONTRACT_PASS')'''
        probe_cmd=command(task,root,solver,runner)[:-2]+['python','-c',probe]
        checked=subprocess.run(probe_cmd,capture_output=True,text=True,timeout=1800)
        if checked.returncode or 'CONTRACT_PASS' not in checked.stdout:
            raise ValueError('CXR risk/id contract invalid: '+checked.stderr[-1200:])
        found=re.search(r'triage_utility_pct \(visible\) = ([\d.]+)',text)
        sites=re.findall(r'^\s*([A-Za-z0-9_-]+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s*$',text,re.M)
        if not found or not sites: raise ValueError('Missing official CXR visible score or per-site output')
        return {'valid':True,'task':task,'metric':float(found[1]),'metric_direction':'higher',
                'components':{f'site_{s}':float(sens)-float(brier) for s,_,_,sens,brier in sites},
                'stdout_tail':text[-1600:]}
    if task=='game2048':
        start=text.find('{')
        data,_=json.JSONDecoder().raw_decode(text[start:])
        if data.get('valid_fraction')!=1 or not isinstance(data.get('mean_score'),(int,float)):
            raise ValueError('2048 public games incomplete or invalid')
        return {'valid':True,'task':task,'metric':data['mean_score'],'metric_direction':'higher',
                'components':{str(x['seed']):x['score'] for x in data['instances']},
                'cpu_seconds_per_game':data.get('cpu_seconds_per_game')}
    if task=='dcf':
        found=re.search(r'median abs valuation error \(out-of-sample, visible\):\s*([\d.]+)',text)
        if not found or 'WARNING:' in text or 'INVALID drivers' in text:
            raise ValueError('DCF public calibration incomplete or invalid: '+text[-800:])
        return {'valid':True,'task':task,'metric':-float(found[1]),
                'raw_mave':float(found[1]),'metric_direction':'research rank; lower raw MAVE is better',
                'stdout_tail':text[-1200:]}
    totals=re.search(r'total conflicts over\s+(\d+)/(\d+) solved graph\(s\)\s*=\s*(\d+)',text)
    if not totals:raise ValueError(f'official graph diagnostics missing: {text[-1000:]}')
    ok,all_count,conf=map(int,totals.groups())
    failed=all_count-ok
    # A killed or invalid graph forfeits that instance only under the official rule.
    # Rank completed cases ahead of missing cases; this is a research surrogate.
    effective=conf+1000000*failed
    return {'valid':failed==0,'task':task,'raw_conflicts':conf,
            'solved_graphs':ok,'total_graphs':all_count,'failed_graphs':failed,
            'effective_conflicts':effective,
            'metric':-effective,'metric_direction':'research surrogate; lower failed/conflicts is better',
            'stdout_tail':text[-2200:],
            'components':{m[0]:-float(m[1]) for m in re.findall(r'^\s*(\S+)\s+\d+\s+[\d.]+s\s+conflicts=\s*(\d+)',text,re.M)}}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=NAMES)
    p.add_argument('task_root',type=Path)
    p.add_argument('solver',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.output.exists():p.error('Refusing to overwrite output')
    if not (args.task_root/'environment'/'Dockerfile').is_file():p.error('official task root missing')
    if not args.solver.is_file():p.error('candidate solver missing')
    try: result=evaluate(args.task,args.task_root,args.solver)
    except Exception as exc:
        result={'valid':False,'task':args.task,'error_type':type(exc).__name__,
                'error':str(exc)[-2000:]}
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['valid'] else 1

if __name__=='__main__':raise SystemExit(main())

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
