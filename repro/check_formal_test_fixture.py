"""Exercise both arms and both task adapters with synthetic solver and metric outputs."""
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import yaml

import formal_test as ft
import bbo_probe as probe
import next_candidate
import local_observation
import task_visible

def generate(config,root,task,folder,history):
    cfg=yaml.safe_load(config.read_text())
    text=(root/'environment/methods/main/solver.py').read_text()+f'\nvariant = {len(history)}\n'
    (folder/'candidate_solver.py').write_text(text)
    events=[]
    for agent in cfg['agents']:
        events.append(dict(event='node_end',node=agent,success=True))
        ft.save(folder/('agent_'+agent+'.json'),dict(content='fixture'))
    for a,others in cfg['topology']['reports_to'].items():
        for b in others:
            events.append(dict(event='handoff',from_node=a,to_node=b,text='',truncated=False,
                               delivery_id=f'{folder.name}/{a}/{b}',payload_sha256=ft.hashlib.sha256(b'').hexdigest()))
    (folder/'nodes.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))

def evaluate_iv(source,folder,image,seconds):
    ids=[r['id'] for r in ft.read(ft.IV_TASK/'environment/data/practice/instances.json')['instances']]
    error=(10-int(folder.name[-3:]))/16
    rows=[dict(device=i,error=error,status='ok',exit_code=0,seconds=1,budget_status='within_budget') for i in ids]
    from iv_public import timing
    for row in rows:row['budget_status']=timing(1)
    text=json.dumps(dict(valid=True,devices=rows,mean_practice_error=error,score=-error))
    (folder/'selfcheck.stdout').write_text(text)
    (folder/'official.stdout').write_text(''.join(f'{i}: error={error:.4f} log10-decades 1.0s\n' for i in ids)+f'mean practice error: {error:.4f}\n')
    return task_visible.iv_receipt(text)

def evaluate_tdd(source,folder,image,seconds):
    ids=[r['case_id'] for r in ft.read(ft.TDD_TASK/'environment/data/visible_cases.json')]
    cases=[dict(case_id=i,correct=True,peak_tdd_nodes=30-int(folder.name[-3:]),
                contraction_time_seconds=.5,planning_time_seconds=.05) for i in ids]
    text=json.dumps(dict(correct=True,cases_total=len(ids),cases_passed=len(ids),cases=cases))
    (folder/'selfcheck.stdout').write_text(text)
    return task_visible.tdd_receipt(text)

def check():
    def selector(packet):
        assert ('history_recovery' in packet)==(arm=='transfer')
        actions=packet['legal']
        return dict(action=actions[1],alternative=actions[0],reason='fixture',expected=True,
                    evidence_id=next(iter(packet['evidence'])),local_test='valid_distinct',score_direction='up')
    original_plan=next_candidate.plan
    with tempfile.TemporaryDirectory() as tmp:
        policy=Path(tmp)/'policy.json'
        ft.save(policy,ft.policy(ft.read(ft.hidden.MANIFEST)['revision']))
        with patch.object(probe,'execute',generate),patch.object(probe,'evaluate_tdd',evaluate_tdd),patch.object(probe,'evaluate_iv',evaluate_iv),patch.object(next_candidate,'plan',lambda out:original_plan(out,selector)),patch.object(probe,'record',lambda out,label,mode:local_observation.record(out,label,mode,lambda *a:{})):
            for task,arm in ft.SLOTS:
                out=Path(tmp)/(task+'_'+arm)
                assert probe.run(out,11,'sha256:'+'f'*64,'fixture',search=True,search_versions=8,iv=task=='iv',tdd=task=='tdd',test_arm=arm,policy_path=policy if arm=='transfer' else None)
                assert ft.read(out/'summary.json')['valid_versions']==8
                assert ft.read(out/'public_selection.json')['winner']['label']=='attempt_007'
                assert (out/'input/frozen_policy.json').exists()==(arm=='transfer')
    print('FORMAL_TEST_FIXTURE_OK slots=4 versions=32 model_calls=0')
if __name__=='__main__':check()
