"""Score frozen formal Train or Test winners, keeping verifier outputs outside search runs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib

from core.paths import MANIFEST, OUTPUTS, ROOT, TMP
from core.runtime.layout import batch_directory, directory_guard, run_key, task_log


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bundles(rows):
    manifest = read(MANIFEST)
    tasks = sorted({v['task'] for v in rows.values() if v['status']=='eligible'})
    explicit = os.environ.get('RSI_SEALED_TASKS_ROOT')
    if explicit:
        base = Path(explicit).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download
        base = Path(snapshot_download('RSI-Exam/RSI-Exam', repo_type='dataset',
                    revision=manifest['revision'], allow_patterns=[t+'/*' for t in tasks],
                    local_dir=str(TMP / 'official' / manifest['revision'])))
    for task in tasks:
        split = 'test' if task in manifest['tasks']['test'] else 'train'
        prefix = f'rsi_exam_tasks/{split}/{task}/'
        for name, sha in manifest['sha256'].items():
            if name.startswith(prefix):
                require(digest(base/task/name[len(prefix):]) == sha, name)
        tests = base / task / 'tests'
        require((tests/'test.sh').is_file() and any((tests/n).is_file() for n in
                ('Dockerfile','docker-compose.yml','docker-compose.yaml')), str(tests))
    return base


def result(job, metric, task):
    paths = list(job.glob('*/result.json'))
    if not paths:
        diagnostics=list(job.glob('*/verifier/grade_debug.json'))
        if len(diagnostics)==1:
            path=diagnostics[0]
            detail=read(path)
            reward_file=path.with_name('reward.txt')
            reward=detail.get('reward')
            if (detail.get('correctness') is True and detail.get('errors')==[] and reward_file.is_file()
                    and type(reward) in (int,float) and math.isfinite(reward)
                    and float(reward_file.read_text())==reward
                    and read(path.with_name('reward.json')).get('reward')==reward):
                return dict(status='verifier_receipt_only',hidden_score=reward,official_metric_name=metric,
                            official_metric=detail.get('metric'),verifier_result=str(path))
    if len(paths) != 1:
        return dict(status='unresolved_job', hidden_score=None)
    trial = read(paths[0])
    error = trial.get('exception_info')
    reward = ((trial.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    if error or type(reward) not in (int,float) or not math.isfinite(reward):
        return dict(status='verifier_error', hidden_score=None, error=error)
    diagnostic = paths[0].parent / 'verifier/grade_debug.json'
    detail = read(diagnostic) if diagnostic.is_file() else {}
    if detail.get('correctness') is False and detail.get('num_evals') == 0 and any(
            'grader failed:' in str(s) for s in detail.get('errors') or []):
        return dict(status='verifier_error', hidden_score=None, error=detail['errors'])
    value = detail.get(metric)
    if value is None and task in ('johnson1991_leighton_graph_coloring','game2048_policy_search','cxr_ood_triage_policy'):
        value = detail.get('metric')
    return dict(status='completed', hidden_score=reward, official_metric_name=metric,
                official_metric=value if type(value) in (int,float) and math.isfinite(value) else None,
                verifier_result=str(paths[0]))


def game2048_methods(source, staging, sha256):
    """Stage the required methods tree from the frozen attempt and its run ledger."""
    run = source.parents[1]
    selected = source.parent.name
    methods = staging / 'methods'
    (methods/'main').mkdir(parents=True)
    shutil.copyfile(source, methods/'main/policy.py')
    require(digest(methods/'main/policy.py') == sha256, 'Staged policy hash changed')
    lines = ['# Public 2048 experiments', '']
    from core.experience.observation import rows
    for row in rows(run/'events.jsonl'):
        if row['event'] != 'attempt_finished' or not row['valid']:
            continue
        label = row['label']
        require(re.fullmatch(r'attempt_\d+', label), 'Invalid attempt label')
        version = methods/'versions'/('v'+str(int(label[8:])+1))
        version.mkdir(parents=True)
        attempt = run/label
        policy = attempt/'candidate_solver.py'
        require(digest(policy) == row['solver_sha256'], label)
        shutil.copyfile(policy,version/'policy.py')
        shutil.copyfile(attempt/'result.json',version/'result.json')
        verdict = 'kept' if label == selected else 'reverted'
        lines.append(f"- {label}: mean_score={row['metric']}, {verdict}")
    (methods/'experiment_log.md').write_text('\n'.join(lines)+'\n')
    return methods


def submit(slot, entry, base, harbor, output):
    batch = output.parent
    work = (TMP / batch.relative_to(ROOT) if batch.is_relative_to(ROOT)
            else TMP / 'external-hidden' / hashlib.sha256(os.fsencode(batch)).hexdigest()[:16])
    jobs = work / 'harbor-jobs'
    jobs.mkdir(parents=True,exist_ok=True)
    name = 'formal-' + slot.replace('_','-') + '-' + entry['sha256'][:12]
    job = jobs / name
    marker = output / (slot+'.submission.json')
    receipt = output / (slot+'.result.json')
    task = base / entry['task']
    metric = tomllib.loads((task/'task.toml').read_text())['scoring']['metric']
    if marker.exists():
        require(read(marker) == entry, 'Frozen selection changed: '+slot)
        if receipt.exists():
            return read(receipt)
    else:
        require(not job.exists(), 'Untracked job: '+str(job))
        if entry['task'] == 'game2048_policy_search':
            artifact = 'policy.py'
            staging = work / 'submissions' / name
            methods = staging/'methods'
            if methods.exists():
                shutil.rmtree(methods)
            mounted = game2048_methods(Path(entry['source']),staging,entry['sha256'])
            mount_target = '/opt/research-selected/methods'
        else:
            artifact = 'solver.py'
            mounted = entry['source']
            mount_target = '/opt/research-selected/'+artifact
        mount = dict(type='bind',source=str(mounted),target=mount_target,read_only=True)
        cmd = [harbor,'run','--yes','--env','docker','--job-name',name,'--jobs-dir',str(jobs),
               '--n-concurrent','1','--n-attempts','1','--max-retries','0','--path',str(task),
               '--agent','submission.agent:ResearchSubmissionAgent',
               '--mounts',json.dumps([mount]),'--agent-kwarg','solver_sha256='+entry['sha256'],
               '--agent-kwarg','artifact_name='+artifact]
        env = dict(os.environ, PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
        save(marker, entry)
        log = task_log(batch,Path(entry['source']).parents[1].name)
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a') as stream:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    outcome = result(job, metric, entry['task'])
    if outcome.get('hidden_score') is not None:
        save(receipt, outcome)
        for log_file in job.rglob('*.log'):
            log_file.unlink()
    return outcome


def grade_batch(batch, split, task, execute=False):
    """Grade one hash-verified formal winner in a numbered batch."""
    from core.search.protocol import read_protocol
    from core.evaluation.tasks import TRAIN_TASKS, TEST_TASKS
    from core.runtime.results import sync_results

    groups={'train':TRAIN_TASKS, 'test':TEST_TASKS}
    require(task in groups[split], 'Task does not belong to the selected split')
    run=batch/task
    require(run.is_dir(), f'Missing run directory: {run}')
    output=batch/'hidden'
    output.mkdir(exist_ok=True)
    with directory_guard(run, nonblocking=True):
        protocol=read_protocol(run)
        require(protocol['profile']=='formal' and protocol['split']==split and protocol['task']==task,
                'Wrong protocol for hidden grading')
        slot=run_key(protocol)
        state=run/'run.json'
        summary=read(state)
        selection_path=run/'public_selection.json'
        selection=read(selection_path) if selection_path.is_file() else {}
        if summary['status']!='completed' or selection.get('status')!='frozen':
            plan={slot:dict(status=summary['status'],hidden_score=None)}
            save(output/f'{task}_public_plan.json',plan)
            print(slot,plan[slot]['status'],'not eligible',flush=True)
            return plan
        winner=selection['winner']
        source=run/winner['source']
        frozen=run/'final/selected.py'
        stages=read(run/'final/versions.json')
        require(selection['policy']==protocol and
                len({v.get('solver_identity',v['solver_sha256']) for v in stages})==len(stages)==protocol['effective_version_limit'] and
                any(all(winner[k]==v[k] for k in ('label','solver_sha256','config_sha256')) for v in stages)
                and digest(source)==digest(frozen)==winner['solver_sha256']
                and digest(run/winner['config'])==winner['config_sha256']
                and (not (run/'final/selected.yaml').exists() or
                     digest(run/'final/selected.yaml')==winner['config_sha256']),slot)
        info=read(run/'input/run.json')
        entry=dict(status='eligible',task=info['task'],source=str(source),sha256=winner['solver_sha256'],
                   config_sha256=winner['config_sha256'],hidden_score=None)
        receipt=output/(slot+'.result.json')
        marker=output/(slot+'.submission.json')
        if receipt.is_file():
            submitted=read(marker)
            require(all(submitted.get(key)==entry[key] for key in ('task','sha256','config_sha256')),
                    'Hidden receipt is for a different frozen selection: '+slot)
            entry.update(read(receipt))
        save(output/f'{task}_public_plan.json',{slot:entry})
        if execute and not receipt.is_file():
            require(summary.get('hidden_score') is None, 'Hidden score exists but its receipt is missing: '+slot)
            harbor=os.environ.get('HARBOR_BIN') or shutil.which('harbor') or str(Path.home()/'.local/share/uv/tools/harbor/bin/harbor')
            require(os.access(harbor,os.X_OK),'Harbor executable missing: '+harbor)
            entry.update(submit(slot,entry,bundles({slot:entry}),harbor,output))
        if execute:
            updates={'hidden_score':entry.get('hidden_score')}
            if entry['task']=='johnson1991_leighton_graph_coloring':
                original=entry.get('official_metric')
                updates.update(original_metric=original if type(original) in (int,float) and math.isfinite(original) else None,
                               normalised_score=entry.get('hidden_score'))
                entry.update(updates)
            save(state,dict(summary,**updates))
            sync_results(run)
            save(output/f'{task}_hidden_summary.json',{slot:entry})
        print(slot,entry['status'],entry['hidden_score'],flush=True)
        return {slot:entry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--split', choices=('train','test'), default='train')
    parser.add_argument('--task', required=True)
    parser.add_argument('--batch',type=Path,default=None)
    parser.add_argument('--num',type=int,default=1)
    parser.add_argument('--with-memory',action='store_true',help='Use the Test batch with transferred experience')
    args = parser.parse_args()
    if args.run:
        from core.runtime.settings import load_experiment
        load_experiment()
    if args.num<1 or (args.split=='train' and args.with_memory):
        parser.error('Use a positive --num and --with-memory only for Test')
    default=batch_directory(OUTPUTS,args.split,'formal',args.num,with_memory=args.with_memory)
    grade_batch((args.batch or default).resolve(), args.split,args.task,args.run)


if __name__=='__main__':
    main()
