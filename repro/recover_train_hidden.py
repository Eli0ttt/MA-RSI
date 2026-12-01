"""Continue independent Train slots under the original recovery lock."""
import argparse
import math
import subprocess
import sys
import tomllib
from pathlib import Path
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'repro'))
import formal_hidden as h
import fcntl

def verify(slot,e,task,folder):
    target=folder/slot
    cached=target/'result.json'
    h.require(h.digest(Path(e['source']))==e['sha256'],slot)
    if cached.is_file():
        r=h.read(cached)
        h.require(r['sha256']==e['sha256'] and (r['num_evals']>0 or r.get('submission_failed') is True) and math.isfinite(r['hidden_score']),slot)
        return r
    if target.exists():
        # A v2 execution records the container identity before launch and exit status before copying receipts.
        marker=target/'execution.json'
        if marker.is_file():
            m=h.read(marker)
            h.require(m['sha256']==e['sha256'],slot)
            detail_path=target/'grade_debug.json'
            detail=h.read(detail_path) if detail_path.exists() else {}
            retryable=(detail.get('num_evals')==0 and detail.get('errors')==
                       ['grader failed: submitted solver is unreadable by the dropped uid']
                       and m.get('delivery')!='container_copy_0444')
            if m.get('exit')==0 and not retryable:
                if not all((target/n).is_file() for n in ('reward.txt','grade_debug.json')):
                    subprocess.run(['docker','cp',m['container']+':/logs/verifier/.',str(target)],check=True)
                return settle(target,m)
        d=target/'grade_debug.json'
        detail=h.read(d) if d.is_file() else {}
        if type(detail.get('num_evals'))!=int or detail['num_evals']!=0:
            return dict(status='inspect_interrupted_verifier',num_evals=detail.get('num_evals'),hidden_score=None,
                        sha256=e['sha256'],diagnostic=str(target),files=sorted(p.name for p in target.iterdir()))
        # Permit a single separate retry of a legacy confirmed-zero failure.
        if marker.exists() and not retryable:
            return dict(status='isolated_zero_evaluations',hidden_score=None,sha256=e['sha256'],diagnostic=str(target))
        archive=folder/'interrupted'
        archive.mkdir(exist_ok=True)
        target.rename(archive/(slot+'-'+uuid4().hex))
    spec=tomllib.loads((task/'task.toml').read_text())['verifier']
    limits=spec['environment']
    image=subprocess.check_output(['docker','build','-q',str(task/'tests')],text=True).strip().splitlines()[-1]
    name='ma-rsi-verify-'+uuid4().hex
    cmd=['docker','run','--name',name,'--network','none','--cpus',str(limits['cpus'])]
    if 'memory_mb' in limits:cmd+=['--memory',str(limits['memory_mb'])+'m']
    # Stage inside the ephemeral container so access does not depend on host mode or ACL.
    # Only public solver bytes are copied. Official /tests retains its image permissions.
    install = ('set -eu; install -d -m 0755 /app /app/methods /app/methods/main; '
               'install -m 0444 /input-solver.py /app/methods/main/solver.py; '
               'echo "$1  /app/methods/main/solver.py" | sha256sum -c -; exec bash /tests/test.sh')
    target.mkdir()
    staged=target/'submitted_solver.py'
    staged.write_bytes(Path(e['source']).read_bytes())
    staged.chmod(0o444)
    h.require(h.digest(staged)==e['sha256'],'Changed submission copy')
    cmd+=['--mount','type=bind,src='+str(staged.resolve())+',dst=/input-solver.py,readonly',
          image,'bash','-c',install,'verify',e['sha256']]
    m=dict(container=name,image=image,sha256=e['sha256'],delivery='container_copy_0444')
    h.save(target/'execution.json',m)
    with (target/'execution.log').open('w') as f:
        try:
            m['exit']=subprocess.run(cmd,timeout=spec['timeout_sec'],stdout=f,stderr=subprocess.STDOUT).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker','stop','-t','1',name],capture_output=True)
            m['timeout']=True
    h.save(target/'execution.json',m)
    subprocess.run(['docker','cp',name+':/logs/verifier/.',str(target)],check=True)
    r=settle(target,m)
    subprocess.run(['docker','rm',name],capture_output=True)
    return r

def settle(target,m):
    d=h.read(target/'grade_debug.json')
    reward=float((target/'reward.txt').read_text())
    errors=d.get('errors',[])
    submission_failed=(d.get('correctness') is False and reward==0 and bool(errors)
                       and all(str(err).startswith('submission failed:') for err in errors))
    scored=(d.get('correctness') is True and d.get('num_evals',0)>0
            and all(str(err).startswith('submission timed out:') for err in errors))
    if (m.get('exit')!=0 or not (scored or submission_failed) or not math.isfinite(reward)
            or reward!=d.get('reward') or reward!=h.read(target/'reward.json').get('reward')):
        return dict(status='inspect_isolated_receipt',sha256=m['sha256'],hidden_score=None,
                    num_evals=d.get('num_evals'),diagnostic=str(target))
    r=dict(status='isolated_official_verifier',sha256=m['sha256'],hidden_score=reward,
           num_evals=d['num_evals'],correctness=d.get('correctness'),submission_failed=submission_failed,image=m['image'])
    h.save(target/'result.json',r)
    return r

def recover(run):
    folder=h.OUT/'recovery'
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows={}
        eligible={}
        for slot,e in h.plan().items():
            rows[slot]=e
            if e['status']!='eligible':continue
            h.require(h.read(h.OUT/(slot+'.submission.json'))==e,slot)
            job=h.OUT/'jobs'/('formal-'+slot.replace('_','-')+'-'+e['sha256'][:12])
            metric=tomllib.loads((ROOT/'rsi_exam_tasks/train'/e['task']/'task.toml').read_text())['scoring']['metric']
            prior=h.result(job,metric,e['task'])
            rows[slot]=dict(prior,sha256=e['sha256'])
            if prior.get('error')==['grader failed: invalid sealed asset metadata: hidden_data.json']:
                diags=list(job.glob('*/verifier/grade_debug.json'))
                h.require(len(diags)==1 and h.read(diags[0]).get('num_evals')==0,slot)
                eligible[slot]=e
        path=folder/'continuation_summary.json'
        if run:
            h.save(path,rows)
        base=h.bundles(eligible) if run and eligible else None
        for slot,e in eligible.items() if run else ():
            try:
                rows[slot]=verify(slot,e,base/e['task'],folder)
            except (OSError,ValueError,KeyError,subprocess.SubprocessError) as err:
                rows[slot]=dict(status='inspect_recovery',error=str(err),hidden_score=None,sha256=e['sha256'])
            h.save(path,rows)
            print(slot,rows[slot]['status'],rows[slot].get('hidden_score'),flush=True)
        if run:
            h.save(h.OUT/'hidden_summary.json',rows)
        if run: print(path)
        else:
            for slot,row in rows.items(): print(slot,row['status'],row.get('hidden_score'))
        return any(r.get('hidden_score') is None and r['status'] not in ('no_public_winner','partial') for r in rows.values())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--recover-zero',action='store_true')
    args=parser.parse_args()
    sys.exit(recover(args.recover_zero) and args.recover_zero)
