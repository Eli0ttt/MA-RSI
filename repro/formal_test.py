"""Four independent formal Test slots. Run qualification separately from paid search."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib


ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'vendor/agent_engine'),str(ROOT/'repro/runner')]
TRAIN=ROOT/'repro/runner/outputs/formal_train'
OLD=ROOT/'repro/runner/outputs/formal_test'
OUT=OLD.with_name('formal_test_memory_v2')
POLICY=OUT/'process_policy.json'
POOL=('deepseek-v4-flash-s1','deepseek-v4-flash-s2','GLM-5.3-Flash','GLM-5.3-W4A8','xiaomi/mimo-v2.6-flash','tencent/hy4-flash')
os.environ['MODEL_POOL']=','.join(POOL)
import formal_hidden as hidden
import memory_cycle
from bbo_probe import run,require_research_backend
from test_process import policy,context
from task_visible import IV_TASK,TDD_TASK,evaluate_iv,evaluate_tdd
from selection import finalize
from formal_hidden import save,read,digest,require

TASKS={'iv':IV_TASK,'tdd':TDD_TASK}
SLOTS=[('iv','control'),('iv','transfer'),('tdd','transfer'),('tdd','control')]

def settings():
    require(os.environ.get('META_MODEL')==POOL[0] and os.environ.get('OPENAI_BASE_URL')=='http://183.230.173.202:36789/v1','Internal gateway or meta model differs')
    require(os.environ.get('OPENROUTER_BASE_URL','').rstrip('/')=='https://openrouter.ai/api/v1','OpenRouter endpoint differs')
    require(all(os.environ.get(k,'').strip() for k in ('OPENAI_API_KEY','OPENROUTER_API_KEY')),'Missing model credentials')
    return require_research_backend()

def code_hash():
    h=hashlib.sha256()
    paths=[ROOT/'train_memory.py',ROOT/'memory_cycle.py',Path(__file__),ROOT/'repro/formal_hidden.py',*sorted((ROOT/'repro/runner').glob('*.py')),
           *sorted((ROOT/'vendor/agent_engine/src').rglob('*.py')),*sorted((ROOT/'repro/seeds/shared').glob('*.yaml'))]
    for p in paths:h.update(p.relative_to(ROOT).as_posix().encode()+bytes.fromhex(digest(p)))
    return h.hexdigest()

def check():
    backend=settings()
    subprocess.run([sys.executable,"-B",str(ROOT/"repro/check_formal_test_fixture.py")],check=True)
    manifest=read(hidden.MANIFEST)
    for p,v in manifest['sha256'].items():
        if '/test/' in p:require(digest(ROOT/p)==v,p)
    if (OUT/'ready.json').exists():
        verified()
        return
    from openai import OpenAI
    client=OpenAI(base_url=os.environ['OPENAI_BASE_URL'],api_key=os.environ['OPENAI_API_KEY'],timeout=240,max_retries=1)
    data=memory_cycle.freeze(OUT,TRAIN,manifest['revision'],client,POOL[0])
    if POLICY.exists():require(read(POLICY)==data,'Prior policy differs')
    else:save(POLICY,data)
    require(context('transfer',manifest['revision'],POLICY,digest(POLICY)) and not context('control',manifest['revision']),'Policy exposure')
    images={}
    for task,root in TASKS.items():
        tag='ma-rsi/test-'+task+'-public:'+manifest['revision'][:8]
        if (OLD/'ready.json').is_file():
            old=read(OLD/'ready.json')
            require(old['revision']==manifest['revision'] and old['models']==list(POOL),'Legacy qualification differs')
            tag=old['images'][task]
        else:
            subprocess.run(['docker','build','-q','-t',tag,str(root/'environment')],check=True)
        images[task]=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',tag],text=True).strip()
        with tempfile.TemporaryDirectory() as d:
            check_fn=evaluate_iv if task=='iv' else evaluate_tdd
            receipt=check_fn(root/'environment/methods/main/solver.py',Path(d),images[task],43200)
            print('STARTER',task,receipt['score'],flush=True)
    # Construct all six adapters through the same routing factory used by MAS nodes.
    from src.models.model import get_model
    for model in POOL:
        adapter=get_model('openai:'+model)
        actual=str(adapter.client.base_url).rstrip('/')
        expected=os.environ['OPENROUTER_BASE_URL' if model in POOL[-2:] else 'OPENAI_BASE_URL'].rstrip('/')
        require(actual==expected,'Model route mismatch: '+model)
    ready=dict(code=code_hash(),policy=digest(POLICY),revision=manifest['revision'],images=images,models=POOL,backend=backend)
    require(not any((OUT/(t+'_'+a)).exists() for t,a in SLOTS),'Unqualified existing slots')
    save(OUT/'ready.json',ready)
    print('FORMAL_TEST_READY models=6 policy_sha256='+ready['policy'],flush=True)

def verified():
    ready=read(OUT/'ready.json')
    require(settings()==ready['backend'] and code_hash()==ready['code'] and digest(POLICY)==ready['policy'],'Qualification changed')
    return ready

def search(task,arm):
    ready=verified()
    image=ready['images'][task]
    require(subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image],text=True).strip()==image,'Public image missing')
    os.environ['MA_RSI_PROBE_IMAGE']=image
    return run(OUT/(task+'_'+arm),11,image,ready['backend'],search=True,search_versions=8,
               iv=task=='iv',tdd=task=='tdd',test_arm=arm,policy_path=POLICY if arm=='transfer' else None)

@contextmanager
def lock(name):
    with (OUT/(name+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def inspect_slot(slot,ready):
    folder=OUT/slot
    task,arm=slot.split('_')
    m=read(folder/'input/run.json')
    require(m['task']==TASKS[task].name and m['arm']==arm and m['group']=='formal_test' and
        m['split']=='test' and m['seed']==11 and m['effective_version_limit']==8 and m['revision']==ready['revision']
        and m['public_image']==ready['images'][task] and m['models']==ready['models']
        and m.get('policy_sha256')==(ready['policy'] if arm=='transfer' else None),slot)
    require(m['backend_version']==ready['backend'] and m['meta_model']==POOL[0]
            and m['task_toml_sha256']==digest(TASKS[task]/'task.toml')
            and m['starter_sha256']==digest(TASKS[task]/'environment/methods/main/solver.py')
            and all(digest(ROOT/'repro/seeds/shared'/(name+'.yaml'))==sha for name,sha in m['parents'].items()),slot)
    p=folder/'input/frozen_policy.json'
    context(arm,m['revision'],p if p.exists() else None,m.get('policy_sha256'))
    status=read(folder/'summary.json')['status']
    if (folder/'budget_expired.json').exists() or status=='partial':
        return 'partial'
    require(status=='completed',f'Inspect interrupted slot {folder}')
    finalize(folder)
    return read(folder/'public_selection.json')['status']

def lane(task):
    ready=verified()
    with lock(task):
        for arm in ('control','transfer'):
            slot=task+'_'+arm
            folder=OUT/slot
            if arm=='control' and (OLD/slot/'public_selection.json').is_file() and not folder.exists():
                folder.symlink_to(OLD/slot,target_is_directory=True)
            if not folder.exists():
                with (OUT/(slot+'.log')).open('a') as stream:
                    rc=subprocess.run(['timeout','-k','5s','43200s',sys.executable,'-Bu',str(__file__),'worker',task,arm],
                                      stdout=stream,stderr=subprocess.STDOUT).returncode
                if rc in (124,137) and (folder/'summary.json').exists():
                    save(folder/'budget_expired.json',dict(status='partial',seconds=43200))
                elif rc:
                    raise RuntimeError(f'Worker {slot} exit {rc}. Inspect {slot}.log')
            status=inspect_slot(slot,ready)
            with lock('summary'):
                path=OUT/'batch_summary.json'
                rows=read(path) if path.exists() else {}
                rows[slot]=status
                save(path,rows)
            print(slot,status,flush=True)

def grade(results):
    hidden.OUT=ROOT/'tmp/formal_test_memory_v2_hidden'
    hidden.OUT.mkdir(parents=True,exist_ok=True)
    rows={}
    for slot,status in results.items():
        if status!='frozen':
            rows[slot]=dict(status=status,hidden_score=None)
            continue
        folder=OUT/slot
        w=read(folder/'public_selection.json')['winner']
        source=folder/w['source']
        require(digest(source)==w['solver_sha256'] and digest(folder/w['config'])==w['config_sha256'],slot)
        rows[slot]=dict(task=read(folder/'input/run.json')['task'],status='eligible',source=str(source),
                        sha256=w['solver_sha256'],config_sha256=w['config_sha256'],hidden_score=None)
    if any(e['status']=='eligible' for e in rows.values()):
        base=hidden.bundles(rows)
        harbor=shutil.which('harbor') or str(Path.home()/'.local/share/uv/tools/harbor/bin/harbor')
        require(os.access(harbor,os.X_OK),'Harbor unavailable')
        for slot,e in rows.items():
            if e['status']=='eligible':e.update(hidden.submit(slot,e,base,harbor))
            save(hidden.OUT/'hidden_summary.json',rows)
    else:save(hidden.OUT/'hidden_summary.json',rows)
    print('Test outcomes:',{k:v['status'] for k,v in rows.items()})
    if any(results[k]=='frozen' and v.get('hidden_score') is None for k,v in rows.items()):raise RuntimeError('Inspect Test verifier receipts')


def finish_if_closed():
    with lock('finish'):
        path=OUT/'batch_summary.json'
        expected={t+'_'+a for t,a in SLOTS}
        if not path.exists() or set(read(path))!=expected:
            return
        ready=verified()
        rows={slot:inspect_slot(slot,ready) for slot in sorted(expected)}
        require(rows==read(path),'Batch changed before closing')
        marker=OUT/'close_receipt.json'
        identity=dict(ready=digest(OUT/'ready.json'),batch=digest(path))
        if marker.exists():
            require(read(marker)==identity,'Closed batch changed')
            return
        try:
            grade(rows)
        finally:
            memory_cycle.post_test(ROOT,OUT,False)
        save(marker,identity)
        print('FORMAL_TEST_CLOSED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','lane','start','worker','finish'])
    p.add_argument('task',nargs='?',choices=TASKS)
    p.add_argument('arm',nargs='?',choices=['control','transfer'])
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='worker':
        if (args.task,args.arm) not in SLOTS: p.error('Missing Test slot')
        search(args.task,args.arm)
    elif args.action=='finish':
        require((OUT/'batch_summary.json').exists() and len(read(OUT/'batch_summary.json'))==len(SLOTS),'Public batch incomplete')
        finish_if_closed()
    else:
        if args.action=='lane' and not args.task: p.error('Specify iv or tdd')
        with lock('prepare'):
            if (OUT/'ready.json').exists(): verified()
            else: check()
        if args.action!='check':
            for task in ([args.task] if args.action=='lane' else TASKS):
                lane(task)
            finish_if_closed()
