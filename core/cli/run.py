"""Qualify and launch one Train or Test task per terminal."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib

from core.evaluation.hidden import read, require, save
from core.evaluation.public import ENTRY
from core.evaluation.tasks import EVALUATORS, TRAIN_TASKS, TEST_TASKS
from core.paths import MANIFEST, OUTPUTS, ROOT, STARTING_MAS, TMP
from core.runtime.batch import run_worker
from core.runtime.layout import batch_directory, directory_guard
from core.runtime.results import sync_results
from core.runtime.generation import require_research_backend
from core.runtime.qualification import verify_setup
from core.search.protocol import PROFILES
from core.runtime.settings import context_chars, inventory_check_timeout, load_experiment, step_limits, version_limit, integer
from core.runtime.providers import meta_model, model_pool, public_routes, seed_model, selector_fallback_model, search_settings
from core.runtime.requests import output_limit, request_policy

GROUPS = {'train': TRAIN_TASKS, 'test': TEST_TASKS}


def image_identity(reference):
    identity = subprocess.check_output(
        ['docker','image','inspect','--format','{{.Id}}',reference], text=True).strip()
    require(re.fullmatch('sha256:[0-9a-f]{64}',identity), 'Invalid public image digest')
    return identity


def code_signature():
    paths = [
        MANIFEST,
        *(ROOT/'core').rglob('*.py'),
        *(ROOT/'submission').rglob('*.py'),
        *STARTING_MAS.glob('*.yaml'),
        *(ROOT/'vendor/agent_engine/src').rglob('*.py'),
        ROOT/'vendor/agent_engine/requirements.txt',
    ]
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(ROOT)).encode()+b'\0'+hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def settings(require_key=False):
    public_routes(require_keys=require_key)
    return require_research_backend()


def starter(split, task, revision):
    root = GROUPS[split][task]
    spec = tomllib.loads((root/'task.toml').read_text())
    tag = 'ma-rsi/'+split+'-'+task+'-public:'+revision[:8]
    process = subprocess.run(['docker','build','-t',tag,str(root/'environment')],
                             timeout=spec['environment']['build_timeout_sec'],
                             capture_output=True,text=True)
    require(process.returncode == 0, (process.stderr or process.stdout)[-5000:])
    image = image_identity(tag)
    source = root/'environment/methods/main'/ENTRY.get(task,'solver.py')
    seconds = spec['agent']['timeout_sec']
    with tempfile.TemporaryDirectory(prefix=task+'-starter-',dir=TMP) as temp:
        receipt = EVALUATORS[task](source,Path(temp),image,seconds)
    if task in ('bbo','inventory'):
        require(receipt['score'] == 0, f'{task} starter differs: {receipt}')
    print('STARTER',task,'score',receipt['score'],'official_seconds',seconds,'image',image,flush=True)
    return image


def qualification_settings(require_keys=False):
    return dict(code_signature=code_signature(), backend=settings(require_key=require_keys),
                routes=public_routes(), model_pool=list(model_pool()), start_model=seed_model(), **search_settings(), meta_model=meta_model(),
                output_token_limit=output_limit(), request_policy=request_policy(), selector_fallback_model=selector_fallback_model(), max_steps=step_limits(), context_chars=context_chars(),
                version_limits={profile:version_limit(profile) for profile in PROFILES},
                selector_failure_limit=integer('SELECTOR_FAILURE_LIMIT'),
                inventory_check_timeout_s=inventory_check_timeout())


def main():
    from core.experience.transfer import load_memory
    from core.search.protocol import sha

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('check','start'))
    parser.add_argument('--split',choices=GROUPS,default='train')
    parser.add_argument('--task',required=True,choices=TRAIN_TASKS | TEST_TASKS)
    parser.add_argument('--profile',choices=PROFILES,default='smoke')
    parser.add_argument('--replicate','--num',type=int,default=1)
    parser.add_argument('--memory',type=Path)
    parser.add_argument('--target-score',type=float)
    args=parser.parse_args()
    task,split,profile=args.task,args.split,args.profile
    if args.target_score is not None and not math.isfinite(args.target_score):
        parser.error('target score must be finite')
    if task not in GROUPS[split]:
        parser.error('task does not belong to the selected split')
    if args.replicate<1:
        parser.error('run number must be positive')
    load_experiment()
    TMP.mkdir(exist_ok=True)
    ready=TMP/f'{split}-{task}-{args.replicate:02d}-ready.json'
    revision=read(MANIFEST)['revision']
    if args.mode=='check':
        expected=qualification_settings()
        verify_setup()
        image=starter(split,task,revision)
        with directory_guard(TMP):
            save(ready,dict(**expected,image=image))
        print(f'{split.upper()}_READY task={task} model_calls=0',flush=True)
        return
    expected=qualification_settings(require_keys=True)
    receipt=read(ready)
    require(all(receipt.get(key)==value for key,value in expected.items()),'Re-run this task’s check after code or settings changes')
    image=receipt['image']
    require(image_identity(image)==image,'Public image digest changed')
    batch=batch_directory(OUTPUTS,split,profile,args.replicate,with_memory=bool(args.memory))
    memory_hash=None
    if args.memory:
        load_memory(args.memory,revision,task,profile)
        memory_hash=sha(args.memory.read_bytes())
    folder=batch/task
    folder.mkdir(parents=True,exist_ok=True)
    with directory_guard(folder, nonblocking=True):
        extra=['--memory',args.memory.resolve()] if args.memory else []
        if args.target_score is not None:
            extra.extend(['--target-score', args.target_score])
        if (folder/'input/run.json').is_file():
            prior=read(folder/'input/run.json')
            require(prior.get('memory_sha256')==memory_hash and prior.get('target_score')==args.target_score,
                    'Existing run used a different target or memory; use a new --num')
        state=run_worker(folder,task,GROUPS[split][task],args.replicate,image,profile,split,extra)
        meta=read(folder/'input/run.json')
        require(meta.get('memory_sha256')==memory_hash,'Existing run used different memory; use a new --num')
        if state=='completed':
            state=read(folder/'public_selection.json')['status']
        sync_results(folder)
    print('RUN_RECORDED '+json.dumps({str(folder.relative_to(ROOT)):state}),flush=True)
    return 0 if (state=='frozen' or profile=='smoke' and state=='completed') else 1


if __name__=='__main__':
    raise SystemExit(main())
