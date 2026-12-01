"""Run and audit a preregistered shared Inventory prefix without executing either arm."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from bbo_probe import ROOT, digest, run, save, require_research_backend
from inventory_fork import TASK, POLICY_SHA, fingerprint, copy_and_read
from local_observation import changes, evidence, read, rows


def audit(prefix, policy, seed=11):
    info,summary=read(prefix/'input/run.json'),read(prefix/'summary.json')
    history=read(prefix/'prefix_history.json')
    ledger=rows(prefix/'events.jsonl')
    completed=[e for e in ledger if e['event']=='attempt_finished']
    if (len(history)!=len(completed) or len(history)!=summary['attempts'] or info['seed']!=seed or summary['seed']!=seed
            or summary['status'] not in ('completed','partial') or info['group']!='inventory_shared_prefix' or info['task']!=TASK.name):
        raise ValueError('Incomplete or mismatched prefix ledger')
    valid=[]
    hashes=set()
    configs={}
    for e,h in zip(completed,history):
        label=e['label']
        row,cfg,_=evidence(prefix,label)
        configs[label]=cfg
        if any(e.get(k)!=v or h.get(k)!=v for k,v in row.items()) or e['artifacts']!=h['artifacts']:
            raise ValueError('History differs from original receipt: '+label)
        if row['valid'] and row['counted']!=(row['solver_sha256'] not in hashes):
            raise ValueError('Incorrect version count')
        if row['counted']:
            if not row['valid']: raise ValueError('Invalid version counted')
            hashes.add(row['solver_sha256'])
            valid.append(row)
    version_keys=('label','team','config_sha256','solver_sha256','metric')
    if ([{k:r[k] for k in version_keys} for r in valid]!=summary['versions']
            or len(valid)!=summary['valid_versions']):
        raise ValueError('Summary version count differs')
    report=dict(seed=seed,task=TASK.name,policy_sha256=fingerprint(policy),public_image=info['public_image'],
                attempts=len(history),valid_versions=len(valid),versions=summary['versions'],
                shared_seconds=summary['elapsed_seconds'],arm_cap=5,arm_executions=0,
                remaining_seconds_per_arm=max(0,info['agent_seconds']-summary['elapsed_seconds']))
    if len(valid)!=4:
        return dict(report,status='incomplete_prefix',eligible=False)
    if [r['team'] for r in valid[:2]] not in (['parallel_proposals','review_revision'],['review_revision','parallel_proposals']):
        raise ValueError('Invalid initial teams')
    base=next(r for r in valid[:2] if r['team']=='review_revision')
    measured=[]
    for r,model in zip(valid[2:],info['review_models'],strict=True):
        diff=changes(configs[base['label']],configs[r['label']])
        if r['parent']!=base['label'] or diff!=[dict(field='agents.review.model_id',before='openai:deepseek-v4-flash-s2',after=model)]:
            raise ValueError('Expected single review binding edit of the same parent')
        measured.append(dict(label=r['label'],model=model,delta=r['metric']-base['metric']))
    return dict(report,parent=base['label'],parent_score=base['metric'],review_edits=measured,
                eligible=all(x['delta']<=0 for x in measured),
                status='triggered' if all(x['delta']<=0 for x in measured) else 'not_triggered')


def main(policy_path, qualification_path, seed=11):
    policy,qual=read(policy_path),read(qualification_path)
    if fingerprint(policy)!=POLICY_SHA or qual['policy_sha256']!=POLICY_SHA:
        raise ValueError('Unexpected candidate policy')
    if seed not in policy['validation']['seeds']:
        raise ValueError('Seed absent from frozen validation protocol')
    manifest=read(ROOT/'rsi_exam_tasks/public_manifest.json')
    if (qual['status']!='qualified' or qual['revision']!=manifest['revision'] or qual['task']!=TASK.name
            or qual['arm_history_digests']['control']!=qual['arm_history_digests']['intervention']
            or qual['isolation_check'] is not True or qual['source_sha256']!=digest(TASK/'environment/methods/main/solver.py')):
        raise ValueError('Inventory qualification mismatch')
    if (os.environ['MODEL_POOL'].split(',')!=policy['validation']['pool'] or os.environ['META_MODEL']!='deepseek-v4-flash-s1'
            or os.environ['OPENAI_BASE_URL']!='http://183.230.173.202:36789/v1' or not os.environ.get('OPENAI_API_KEY')):
        raise ValueError('Expected the four internal models and internal gateway')
    image=qual['image']
    if subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',image],text=True).strip()!=image:
        raise ValueError('Qualified image unavailable')
    os.environ['MA_RSI_PROBE_IMAGE']=image
    out=ROOT/'repro/runner/outputs'/f'inventory_pair_seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    prefix=out/'shared'
    with (out/'.prefix.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.monotonic()
        fresh=not prefix.exists()
        if fresh:
            backend=require_research_backend()
            run(prefix,seed,image,backend,inventory=True)
        if not (prefix/'prefix_history.json').is_file():
            raise RuntimeError('Interrupted prefix; retain its ledger and log for recovery')
        if read(prefix/'input/run.json')['public_image']!=image:
            raise ValueError('Prefix image changed')
        report=audit(prefix,policy,seed)
        if report['eligible']:
            history=read(prefix/'prefix_history.json')
            dest=out/'branches'
            # Publish the two independent snapshots together.
            if not dest.exists():
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    pair=Path(temp)/'branches'
                    pair.mkdir()
                    hashes={arm:copy_and_read(prefix,history,pair/arm) for arm in ('control','intervention')}
                    if len(set(hashes.values()))!=1: raise ValueError('Branch history mismatch')
                    save(pair/'digests.json',hashes)
                    pair.rename(dest)
            stored=read(dest/'digests.json')
            for arm in ('control','intervention'):
                branch=dest/arm
                index=read(branch/'reader_check/history_index.json')
                if index!=history: raise ValueError('Stored fork history differs')
                sources={p.name:digest(p) for p in (prefix/'input').iterdir()}
                if {p.name:digest(p) for p in (branch/'input').iterdir()}!=sources:
                    raise ValueError('Stored fork inputs differ')
                files={}
                for entry in history:
                    for key,path in entry['artifacts'].items():
                        rel=Path(entry['label'])/path
                        files[entry['label']+'/'+key]=digest(prefix/rel)
                        if digest(branch/rel)!=files[entry['label']+'/'+key]:
                            raise ValueError('Stored fork artifact differs: '+str(rel))
                if stored[arm]!=fingerprint(dict(index=index,artifacts=files,inputs=sources)):
                    raise ValueError('Stored fork fingerprint differs')
            report['history_digests']=stored
        prior=out/'prefix_report.json'
        if prior.exists():
            elapsed=read(prior)['shared_seconds']
        else:
            now=time.monotonic()-started
            elapsed=max(report['shared_seconds'],now) if fresh else report['shared_seconds']+now
        report.update(shared_seconds=elapsed,remaining_seconds_per_arm=max(0,read(prefix/'input/run.json')['agent_seconds']-elapsed))
        save(out/'prefix_report.json',report)
        print(json.dumps(report,ensure_ascii=False),flush=True)
        print('INVENTORY_PREFIX_RECORDED')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('policy',type=Path)
    parser.add_argument('qualification',type=Path)
    parser.add_argument('--seed', type=int, default=11, choices=(11,29))
    args=parser.parse_args()
    main(args.policy,args.qualification,args.seed)
