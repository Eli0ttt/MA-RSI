"""One server audit and a separate, sequential formal Train launch."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT=Path(__file__).resolve().parents[1]
RUNNER=ROOT/'repro/runner'
TMP=ROOT/'tmp'
OUT=RUNNER/'outputs'
BATCH=OUT/'formal_train'
READY=TMP/'formal-train-ready.json'
sys.path[:0] = [str(ROOT / 'vendor/agent_engine'), str(RUNNER)]

TASKS={'bbo':'bbo_noisy_continuous','inventory':'bbo_simopt_inventory',
       'graph':'johnson1991_leighton_graph_coloring','dcf':'finscope_dcf_valuation'}
PROBES={'bbo':'bbo_search_11_20261127T130059Z_463178',
        'inventory':'inventory_search_11_20261128T101816Z_3684060',
        'graph':'graph_search_11_20261128T113647Z_3878959',
        'dcf':'dcf_search_11_20261128T123814Z_4036857'}
IV='iv_probe_11_20261128T135410Z_56209'
SEEDS=(11,29,47)
POOL='deepseek-v4-flash-s1,deepseek-v4-flash-s2,GLM-5.3-Flash,GLM-5.3-W4A8'

def read(p): return json.loads(p.read_text())

def save(p,data):
    stage=p.with_suffix('.tmp')
    stage.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    stage.replace(p)

def require(test,msg):
    if not test: raise ValueError(msg)

def call(*args,env=None):
    subprocess.run([str(x) for x in args],cwd=ROOT,check=True,env=env)

def image_exists(digest):
    require(re.fullmatch('sha256:[0-9a-f]{64}',digest),'Invalid image digest')
    identity=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',digest],text=True).strip()
    require(identity==digest,'Image digest differs')

def code_signature():
    paths=[Path(__file__).resolve(),ROOT/'rsi_exam_tasks/public_manifest.json',ROOT/'repro/check_setup.py',
           *RUNNER.glob('*.py'),RUNNER/'run.sh',*(ROOT/'repro/seeds/shared').glob('*.yaml'),
           *(ROOT/'vendor/agent_engine/src').rglob('*.py')]
    h=hashlib.sha256()
    for p in sorted(set(paths)):
        h.update(str(p.relative_to(ROOT)).encode()+b'\0'+hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()

def settings():
    require(os.environ.get('MODEL_POOL')==POOL and os.environ.get('META_MODEL')==POOL.split(',')[0],
            'Incorrect Train model pool or meta model')
    require(os.environ.get('MAX_VALID_VERSIONS')=='8' and
            os.environ.get('OPENAI_BASE_URL')=='http://183.230.173.202:36789/v1' and
            bool(os.environ.get('OPENAI_API_KEY','').strip()),'Check Train gateway, local key and version limit')
    require(os.environ.get('PYTHONOPTIMIZE','') in ('','0') and __debug__,'Enable Python check assertions')
    from task_runtime import require_research_backend
    return require_research_backend()

def gateway(model):
    from openai import OpenAI
    require(os.environ.get('OPENAI_BASE_URL')=='http://183.230.173.202:36789/v1','Unexpected gateway')
    try:
        with OpenAI(api_key=os.environ['OPENAI_API_KEY'],base_url=os.environ['OPENAI_BASE_URL'],
                    max_retries=0,timeout=float(os.environ['MODEL_REQUEST_TIMEOUT_SEC'])) as client:
            reply=client.chat.completions.create(model=model,messages=[dict(role='user',content='Reply OK.')],
                                                 max_tokens=16,temperature=0)
            require(bool(reply.choices),'No choices')
    except Exception as exc:
        raise RuntimeError(f'{model}: {type(exc).__name__} status={getattr(exc,"status_code",None)}') from None

def legacy():
    old=[RUNNER/n for n in ('skill_memory.py','state.py','task_pipeline.py')]
    old+=[ROOT/'repro/skill/skills.json']
    for name in ('roles.json','experiences.json'):
        old.extend((ROOT/'repro/memory').glob('*/'+name))
    require(not any(p.exists() for p in old),'Retired memory files remain')

def cleanup_list():
    # Only known development outputs and their exact sibling run logs are owned by this batch.
    names=[*PROBES.values(),IV,'inventory_pair_seed11','inventory_pair_seed29',
           'inventory_transfer_closeout.json','bbo_probe_11_20261127T091843Z_3986008',
           'bbo_probe_11_20261127T070655Z_3472507']
    targets=[p for n in names for p in (OUT/n,OUT/(n+'.log')) if p.exists()]
    require(all(not p.is_symlink() for p in targets) and not OUT.is_symlink(),'Unexpected output symlink')
    return sorted(p.name for p in targets)

def starter(task):
    from bbo_probe import public_check
    from inventory_fork import evaluate_inventory
    from task_visible import evaluate_graph,evaluate_dcf
    root=ROOT/'rsi_exam_tasks/train'/TASKS[task]
    meta=read(OUT/PROBES[task]/'input/run.json')
    image=meta['public_image']
    image_exists(image)
    source=root/'environment/methods/main'/('forecaster.py' if task=='dcf' else 'solver.py')
    seconds=tomllib.loads((root/'task.toml').read_text())['agent']['timeout_sec']
    require(meta['agent_seconds']==seconds and meta['task']==TASKS[task],'Task protocol differs')
    with tempfile.TemporaryDirectory(prefix='formalcheck-',dir=TMP) as tmp:
        work=Path(tmp)
        if task=='bbo':
            os.environ['MA_RSI_PROBE_IMAGE']=image
            receipt=public_check(source,work)
        else:
            fn={'inventory':evaluate_inventory,'graph':evaluate_graph,'dcf':evaluate_dcf}[task]
            receipt=fn(source,work,image,seconds)
    expected={'bbo':0.,'inventory':0.,'dcf':-.2899}
    if task in expected: require(receipt['score']==expected[task],f'{task} starter differs: {receipt}')
    # Graph starter has a wall backstop. Its validity and graph totals are verified by evaluate_graph.
    print('STARTER',task,'score',receipt['score'],'official_seconds',seconds,'image',image)
    return image

def audit():
    READY.unlink(missing_ok=True)
    errors=[]
    def test(label,fn,*args):
        try:
            value=fn(*args)
            print('PASS',label,flush=True)
            return value
        except Exception as exc:
            errors.append(label)
            print('FAIL',label,str(exc),flush=True)
    backend=test('settings_and_backend',settings)
    for model in POOL.split(','):
        test('internal_gateway_'+model,gateway,model)
    test('legacy_state',legacy)
    test('runner_syntax',call,'bash','-n',RUNNER/'run.sh')
    env=dict(os.environ)
    env.pop('OPENAI_API_KEY',None)
    env.pop('OPENROUTER_API_KEY',None)
    def check(script,*args):
        call(sys.executable,'-B',script,*args,env=env)
    test('public_manifest',check,ROOT/'repro/check_setup.py')
    graph=TMP/'ma-rsi-graph-starter.log'
    dcf=TMP/'ma-rsi-dcf-starter.log'
    for name,args in [
            ('check_train_entry',[]),('check_bbo_eight',[]),('check_inventory_trigger',[]),
            ('check_inventory_pair',[]),('check_formal_evidence',[graph,dcf]),
            ('check_graph_search',[graph]),('check_dcf_search',[dcf]),('check_iv_search',[]),
            ('check_test_policy',[TMP/'ma-rsi-test-probe-policy.json']),
            ('check_train_probes',[*(OUT/n for n in PROBES.values()),'--output',TMP/'ma-rsi-train-probe-audit.json'])]:
        test(name,check,TMP/(name+'.py'),*args)
    test('iv_real_replay',check,RUNNER/'selection.py',OUT/IV)
    images={task:test(task+'_image_and_starter',starter,task) for task in TASKS}
    cleanup=test('cleanup_preview',cleanup_list)
    if errors: raise SystemExit('FORMAL_TRAIN_CHECK_FAILED '+','.join(errors))
    other=sorted(p.name for p in OUT.iterdir() if p.name not in cleanup and p.name!='formal_train')
    ready=dict(images=images,backend=backend,cleanup=cleanup,other_outputs_preserved=other,
               code_signature=code_signature(),tasks=TASKS,seeds=SEEDS,valid_version_cap=8)
    save(READY,ready)
    print('CLEANUP_ON_START',json.dumps(cleanup),'OTHER_OUTPUTS_PRESERVED',json.dumps(other))
    print('FORMAL_TRAIN_READY tasks=4 repeats=3 max_versions=8 internal_health_calls=4 openrouter_calls=0')

def start():
    receipt=read(BATCH/'plan.json') if (BATCH/'plan.json').exists() else read(READY)
    require(receipt['code_signature']==code_signature() and receipt['backend']==settings(),'Code or backend changed after audit')
    call(sys.executable,'-B',ROOT/'repro/check_setup.py')
    for image in receipt['images'].values(): image_exists(image)
    require(not OUT.is_symlink() and not BATCH.is_symlink(),'Unexpected batch path')
    BATCH.mkdir(exist_ok=True)
    plan=BATCH/'plan.json'
    if plan.exists(): require(read(plan)==receipt,'Existing batch has a different protocol')
    else:
        require(not list(BATCH.iterdir()),'Unrecognized existing formal results')
        require(cleanup_list()==receipt['cleanup'],'Development output list changed; repeat audit')
        save(plan,receipt)
    if not (BATCH/'cleanup-complete.json').exists():
        for name in receipt['cleanup']:
            p=OUT/name
            require(name==Path(name).name and name!='formal_train' and not p.is_symlink(),'Invalid cleanup target')
            if p.exists():
                require(name in cleanup_list(),'Unknown cleanup target')
                if p.is_dir(): shutil.rmtree(p)
                else: p.unlink()
        save(BATCH/'cleanup-complete.json',receipt['cleanup'])
    env=dict(os.environ,MA_RSI_FORMAL_BATCH='1')
    env.pop('OPENROUTER_API_KEY',None)
    outcomes={}
    from selection import finalize
    for seed in SEEDS:
        for task in TASKS:
            key=f'{task}_{seed}'
            folder=BATCH/key
            image=receipt['images'][task]
            env.update(MA_RSI_TRAIN_IMAGE=image,MA_RSI_GRAPH_IMAGE=receipt['images']['graph'],
                       MA_RSI_DCF_IMAGE=receipt['images']['dcf'])
            if not folder.exists():
                rc=subprocess.run(['bash',str(RUNNER/'run.sh'),'--train-'+task,str(seed)],cwd=ROOT,env=env).returncode
                require(folder.is_dir(),f'{key} failed before creating its run (exit {rc}); correct the environment and resume')
            meta=read(folder/'input/run.json')
            require(meta.get('formal_train') and meta['task']==TASKS[task] and meta['seed']==seed and
                    meta['public_image']==image and meta['effective_version_limit']==8,f'{key}: incompatible prior run')
            summary=read(folder/'summary.json')
            state=summary['status']
            if state=='completed':
                # Existing selection is safe to replay. A missing selection after interruption needs inspection.
                require((folder/'public_selection.json').is_file(),f'{key}: missing final selection; inspect its log')
                state='frozen' if finalize(folder) else 'recheck_disagreement'
            elif state!='partial':
                raise RuntimeError(f'{key}: unfinished worker; inspect before resuming')
            outcomes[key]=dict(status=state,versions=summary['valid_versions'],attempts=summary['attempts'])
            save(BATCH/'batch_summary.json',outcomes)
    frozen=sum(v['status']=='frozen' for v in outcomes.values())
    print(f'FORMAL_BATCH_RECORDED runs={len(outcomes)} frozen={frozen}',flush=True)

    call(sys.executable,'-Bu',ROOT/'repro/formal_hidden.py','--run')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['check','start'])
    mode=p.parse_args().mode
    TMP.mkdir(exist_ok=True)
    with (TMP/'formal-train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='check': audit()
        else: start()
