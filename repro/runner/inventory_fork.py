"""Inventory qualification: one official starter receipt, two independent history readers."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

from task_visible import checked_output

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'vendor/agent_engine'))
TASK = ROOT/'rsi_exam_tasks/train/bbo_simopt_inventory'
POLICY_SHA = 'a5b29b1933c61a431e080c143a3e9ef56ebdff472a72a0f238e994ebb7e0deb5'


def fingerprint(data):
    encoded = json.dumps(data, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_receipt(output, task):
    pattern = (r'^visible raw_metric = ([\d.eE+-]+); mapped reward = ([\d.eE+-]+); '
               r'(\d+) cases x (\d+) repeats x (\d+) queries$')
    matches = re.findall(pattern, output, re.M)
    if len(matches)!=1:
        raise ValueError('Expected one official Inventory summary line')
    raw, reward, cases, repeats, budget = matches[0]
    raw, reward = float(raw),float(reward)
    if not all(math.isfinite(x) and 0<=x<=1 for x in (raw,reward)):
        raise ValueError('Invalid official Inventory score')
    data = task/'environment/data'
    public = json.loads((data/'visible.json').read_text())
    anchors = json.loads((data/'visible_anchors.json').read_text())
    if tuple(map(int,(cases,repeats,budget)))!=(len(public['instances']),anchors['n_seeds'],public['budget']):
        raise ValueError('Receipt disagrees with public cases, repetitions or query budget')
    return dict(raw_metric=raw,score=reward,score_field='mapped_reward',direction='higher',
                n_instances=int(cases),n_seeds=int(repeats),budget=int(budget))


def evaluate_inventory(source, work, image, seconds):
    output = checked_output('inventory', TASK, source, work, image, seconds)
    return parse_receipt(output,TASK)


def copy_and_read(prefix,history,arm):
    from src.tools.subset_generation import ReadHistory
    arm.mkdir()
    shutil.copytree(prefix/'input',arm/'input')
    inputs={p.name:file_hash(p) for p in (arm/'input').iterdir()}
    if inputs!={p.name:file_hash(p) for p in (prefix/'input').iterdir()}:
        raise ValueError('Frozen task or parent input changed')
    for record in history:
        label=record['label']
        if not re.fullmatch(r'attempt_\d+',label):
            raise ValueError('Invalid label')
        for relative in record['artifacts'].values():
            rel=Path(relative)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Invalid artifact path')
            src=prefix/label/rel
            dst=arm/label/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
    # The actual reader resolves indexed artifacts relative to the next attempt.
    context=arm/'reader_check'
    context.mkdir()
    (context/'history_index.json').write_text(json.dumps(history,ensure_ascii=False))
    reader=ReadHistory(context,'writer',TASK,'inventory')
    index=json.loads(reader.forward('index'))
    if index!=history:
        raise ValueError('Reader index differs from frozen prefix')
    checks={}
    for record in index:
        label=record['label']
        for field,relative in record['artifacts'].items():
            endpoint=f'{label}/{field}'
            offset=0
            parts=[]
            while offset is not None:
                page=json.loads(reader.forward(f'{endpoint}/{offset}'))
                parts.append(page['text'])
                next_offset=page['next_offset']
                if next_offset is not None and next_offset<=offset:
                    raise ValueError('History pagination did not advance')
                offset=next_offset
            reader_text=''.join(parts)
            original=prefix/label/relative
            if reader_text!=original.read_text() or file_hash(arm/label/relative)!=file_hash(original):
                raise ValueError(f'Fork differs at {endpoint}')
            checks[endpoint]=file_hash(original)
    return fingerprint(dict(index=index,artifacts=checks,inputs=inputs))


def qualify(policy_path, report_path):
    policy=json.loads(policy_path.read_text())
    if fingerprint(policy)!=POLICY_SHA:
        raise ValueError('Policy differs from the frozen stage-5 candidate')
    if policy['validation']['target_task']!=TASK.name or policy['active_rules']:
        raise ValueError('Unexpected target or active rules')
    manifest=json.loads((ROOT/'rsi_exam_tasks/public_manifest.json').read_text())
    expected={k:v for k,v in manifest['sha256'].items() if k.startswith(TASK.relative_to(ROOT).as_posix()+'/')}
    actual={p.relative_to(ROOT).as_posix():file_hash(p) for p in TASK.rglob('*') if p.is_file()}
    if not expected or actual!=expected:
        raise ValueError('Inventory task files differ from stage 0')
    from src.tools.subset_generation import ReadHistory
    meta=tomllib.loads((TASK/'task.toml').read_text())
    tag='ma-rsi/inventory-public:'+manifest['revision'][:7]
    subprocess.run(['docker','build','-q','-t',tag,str(TASK/'environment')],check=True,
                   timeout=meta['environment']['build_timeout_sec'])
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',tag],text=True).strip()
    if not re.fullmatch(r'sha256:[0-9a-f]{64}',image):
        raise ValueError('Missing immutable image ID')
    report_path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=report_path.parent) as tmp:
        root=Path(tmp)
        prefix=root/'prefix'
        label='attempt_000'
        work=prefix/label
        work.mkdir(parents=True)
        inputs=prefix/'input'
        inputs.mkdir()
        shutil.copyfile(TASK/'instruction.md',inputs/'instruction.md')
        for name in ('parallel_proposals.yaml','review_revision.yaml'):
            shutil.copyfile(ROOT/'repro/seeds/shared'/name,inputs/name)
        source=work/'candidate_solver.py'
        shutil.copyfile(TASK/'environment/methods/main/solver.py',source)
        receipt=evaluate_inventory(source,work,image,meta['agent']['timeout_sec'])
        (work/'receipt.json').write_text(json.dumps(receipt))
        history=[dict(label=label,kind='official_starter_fixture',valid=True,counted=False,
                      metric=receipt['score'],solver_sha256=file_hash(source),
                      artifacts=dict(source=source.name,receipt='receipt.json',stdout='selfcheck.stdout'))]
        hashes={arm:copy_and_read(prefix,history,root/arm) for arm in ('control','intervention')}
        if len(set(hashes.values()))!=1:
            raise ValueError('Arm histories differ')
        # Check isolation by a real write to the disposable intervention copy.
        (root/'intervention'/label/source.name).write_text('isolation sentinel')
        if file_hash(root/'control'/label/source.name)!=history[0]['solver_sha256'] or file_hash(source)!=history[0]['solver_sha256']:
            raise ValueError('Branch write changed shared or control source')
        report=dict(status='qualified',task=TASK.name,revision=manifest['revision'],image=image,
                    policy_sha256=POLICY_SHA,public_receipt=receipt,arm_history_digests=hashes,
                    isolation_check=True,source_sha256=file_hash(source),official_stdout=(work/'selfcheck.stdout').read_text(),
                    formal_versions=0,rule_trigger_evaluated=False)
        temp=root/'report.json'
        temp.write_text(json.dumps(report,indent=2)+'\n')
        os.replace(temp,report_path)
    print(json.dumps(report,ensure_ascii=False))
    print('INVENTORY_FORK_OK')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('policy',type=Path)
    parser.add_argument('--report',type=Path,default=Path('./tmp/ma-rsi-inventory-fork.json'))
    args=parser.parse_args()
    qualify(args.policy,args.report)
