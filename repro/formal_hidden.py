"""Score frozen formal Train winners, keeping verifier outputs outside search runs."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'repro/runner/outputs/formal_train'
OUT = ROOT / 'tmp/formal_hidden'
MANIFEST = ROOT / 'rsi_exam_tasks/public_manifest.json'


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


def plan():
    manifest = read(MANIFEST)
    rows = {}
    for slot, summary in read(BATCH / 'batch_summary.json').items():
        run = BATCH / slot
        meta = read(run / 'input/run.json')
        if summary['status']=='partial':
            actual=read(run/'summary.json')
            require(actual['status']=='partial' and meta.get('formal_train') and meta['split']=='train' and meta['revision']==manifest['revision'],slot)
            rows[slot]=dict(status='partial',hidden_score=None)
            continue
        selection = read(run / 'public_selection.json')
        actual = read(run / 'summary.json')
        task = meta['task']
        require(meta['formal_train'] and meta['split'] == 'train' and
                task in manifest['tasks']['train'] and meta['revision'] == manifest['revision']
                and actual['valid_versions'] == summary['versions'] == 8 and
                selection['status'] == summary['status'], slot)
        versions = actual['versions']
        require(len(versions) == len({v['solver_sha256'] for v in versions}) == 8, slot)
        for v in versions:
            attempt = run / v['label']
            receipt = read(attempt / 'result.json')
            require(receipt['valid'] and receipt['counted'] and all(
                digest(attempt / file) == v[key] == receipt[key]
                for file, key in [('candidate_solver.py','solver_sha256'), ('config.yaml','config_sha256')]
            ), str(attempt))
        winner = selection['winner']
        if winner is None:
            require(selection['status'] == 'recheck_disagreement', slot)
            rows[slot] = dict(status='no_public_winner', hidden_score=None)
            continue
        require(selection['status'] == 'frozen' and any(
            all(winner[k] == v[k] for k in ('label','solver_sha256','config_sha256')) for v in versions
        ) and winner['source'] == winner['label'] + '/candidate_solver.py', slot)
        rows[slot] = dict(status='eligible', task=task, label=winner['label'],
                          source=str(run / winner['source']), sha256=winner['solver_sha256'],
                          config_sha256=winner['config_sha256'], hidden_score=None)
    return rows


def log_report(rows):
    counts = {}
    pattern = re.compile(r'reached max steps|\bWARNING\b|\bERROR\b|Traceback \(most recent call last\)|Error code: (?:429|500)', re.I)
    for name in [*rows, 'ma-rsi-formal-train-run']:
        path = ROOT / 'tmp' / (name + '.log')
        if not path.is_file():
            counts[name] = {'status':'missing'}
            continue
        hits = Counter()
        samples = {}
        with path.open(errors='replace') as stream:
            for line_no, line in enumerate(stream, 1):
                for key in set(m.group().lower() for m in pattern.finditer(line)):
                    hits[key] += 1
                    refs = samples.setdefault(key, [])
                    if len(refs) < 12:
                        refs.append(line_no)
        counts[name] = dict(matching_lines=hits, first_line_numbers=samples)
    save(OUT / 'log_scan.json', counts)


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
                    local_dir=str(OUT / 'official' / manifest['revision'])))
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
    if value is None and task in ('johnson1991_leighton_graph_coloring','finscope_dcf_valuation'):
        value = detail.get('metric')
    return dict(status='completed', hidden_score=reward, official_metric_name=metric,
                official_metric=value if type(value) in (int,float) and math.isfinite(value) else None,
                verifier_result=str(paths[0]))


def submit(slot, entry, base, harbor):
    jobs = OUT / 'jobs'
    jobs.mkdir(exist_ok=True)
    name = 'formal-' + slot.replace('_','-') + '-' + entry['sha256'][:12]
    job = jobs / name
    marker = OUT / (slot+'.submission.json')
    task = base / entry['task']
    metric = tomllib.loads((task/'task.toml').read_text())['scoring']['metric']
    if marker.exists():
        require(read(marker) == entry, 'Frozen selection changed: '+slot)
    else:
        require(not job.exists(), 'Untracked job: '+str(job))
        artifact = 'forecaster.py' if slot.startswith('dcf_') else 'solver.py'
        mount = dict(type='bind',source=entry['source'],target='/opt/research-selected/'+artifact,read_only=True)
        cmd = [harbor,'run','--yes','--env','docker','--job-name',name,'--jobs-dir',str(jobs),
               '--n-concurrent','1','--n-attempts','1','--max-retries','0','--path',str(task),
               '--agent','submission.agent:ResearchSubmissionAgent','--model','deepseek-v4-flash-s1',
               '--mounts',json.dumps([mount]),'--agent-kwarg','solver_sha256='+entry['sha256'],
               '--agent-kwarg','artifact_name='+artifact]
        env = dict(os.environ, PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
        save(marker, entry)
        with (OUT/(slot+'.harbor.log')).open('w') as stream:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return result(job, metric, entry['task'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = plan()
        log_report(rows)
        save(OUT/'public_plan.json',rows)
        print('Public eligibility:',dict(Counter(r['status'] for r in rows.values())),flush=True)
        if not args.run:
            return
        harbor = shutil.which('harbor') or str(Path.home()/'.local/share/uv/tools/harbor/bin/harbor')
        require(os.access(harbor,os.X_OK),'Harbor executable missing: '+harbor)
        base = bundles(rows)
        for slot, entry in rows.items():
            if entry['status']=='eligible':
                entry.update(submit(slot,entry,base,harbor))
            save(OUT/'hidden_summary.json',rows)
            print(slot,entry['status'],entry['hidden_score'],flush=True)
        from recover_train_hidden import recover
        if recover(True):
            raise SystemExit('Inspect tmp/formal_hidden/recovery/continuation_summary.json')

if __name__=='__main__':
    main()
