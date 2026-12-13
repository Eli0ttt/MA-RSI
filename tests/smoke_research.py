from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from dotenv import dotenv_values
import yaml

from core.experience import observation
from core.runtime.generation import TOOLS, validate_yaml
from core.runtime.providers import seed_model, seed_document
from core.search import evolution, worker
from core.search.topology import compile_edit, terminal_id

os.environ.update(dotenv_values('env/experiment.env.example'))
# This fixture isolates topology mutations from paired controls.
os.environ['MAS_EXPLORATION_TRIALS']='0'
cfg=seed_document(yaml.safe_load(Path('configs/mas/parallel_proposals.yaml').read_text()))
rewire = {'remove_edges':[['proposal','writer']], 'add_edges':[['proposal','alternative']]}
expanded = {'add_nodes':[{'id':'design_audit','role':'contract reviewer','prompt':'Check interfaces and time budget.'},
                         {'id':'solver_builder','role':'implementation','prompt':'Implement and preflight the solver.'}],
            'add_edges':[['proposal','design_audit'],['design_audit','solver_builder'],['solver_builder','writer']]}
for spec,model,ref in zip(expanded['add_nodes'],['bigai:GLM-5.3-Flash',seed_model()],['alternative','proposal']):
    spec.update(model_id=model,evidence_id='attempt_000/node/'+ref,model_reason='Use observed delivery for a complementary verification role')
shrunk = {'remove_nodes':['alternative','review']}
rewired = compile_edit(cfg,'rewire',rewire)
assert sum(map(len,rewired['topology']['reports_to'].values()))==sum(map(len,cfg['topology']['reports_to'].values()))
assert len(rewired['agents'])==len(cfg['agents'])
result=compile_edit(rewired,'expand',expanded)
assert len(result['agents'])==len(cfg['agents'])+2
for node in ('design_audit','solver_builder'):
    agent=result['agents'][node]
    assert agent['model_id']==next(s['model_id'] for s in expanded['add_nodes'] if s['id']==node) and set(agent['tools'])==TOOLS
assert result['agents']['proposal']==cfg['agents']['proposal']
assert evolution.verified_diff(rewired,result,'topology',expanded,'expand')
smaller=compile_edit(result,'shrink',shrunk)
assert terminal_id(smaller)=='writer'
assert validate_yaml(yaml.safe_dump(smaller))[1]=='writer'
rerouted=compile_edit(smaller,'rewire',{'remove_nodes':['design_audit'],'add_edges':[['proposal','solver_builder']]})
assert terminal_id(rerouted)=='writer' and len(rerouted['agents'])==3
changed=deepcopy(result); changed['agents']['proposal']['prompt']='unregistered overwrite'
for mode,invalid in (('rewire',expanded),('rewire',{'remove_nodes':['writer']}),('shrink',{'remove_nodes':['writer']}),('shrink',expanded),
                     ('expand',dict(expanded,remove_nodes=['review'])),('expand',{}),('shrink',{}),
                     ('rewire',{'add_edges':[['writer','proposal']]})):
    try:
        compile_edit(cfg,mode,invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Accepted invalid {mode}: {invalid}')
try:
    evolution.verified_diff(rewired,changed,'topology',expanded,'expand')
except ValueError:
    pass
else:
    raise AssertionError('Incumbent prompt overwritten')

def generate(config,root,task,folder,history):
    config=yaml.safe_load(config.read_text())
    text=(root/'environment/methods/main/solver.py').read_text()
    (folder/'candidate_solver.py').write_text(text+f'\nfixture={int(folder.name[-3:])}\n')
    events=[]
    for name,node in config['agents'].items():
        (folder/f'agent_{name}.json').write_text(json.dumps(dict(content=f'{name} report')))
        events += [dict(event='node_start',node=name,role=node['role'],time_ns=0),
                   dict(event='node_end',node=name,success=True,time_ns=100)]
    for source,targets in config['topology']['reports_to'].items():
        for target in targets:
            payload='public fixture handoff'
            events.append(dict(event='handoff',from_node=source,to_node=target,text=payload,
                delivery_id=f'{folder.name}/{source}/{target}',payload_sha256=observation.sha(payload.encode()),
                truncated=False))
    (folder/'nodes.jsonl').write_text(''.join(json.dumps(event)+'\n' for event in events))

def assess(source,folder,image,seconds,name=None):
    result=dict(score=int(source.parent.name[-3:])/10,score_final=0,score_anytime=0,mean_final_latent_objective=0)
    (folder/'selfcheck.stdout').write_text(json.dumps(result)+'\n')
    return result

original_plan=evolution.plan
actions=[]
def simulated_selector(packet):
    sequence = [
        ('rewire',rewire),
        ('expand', expanded),
        ('shrink', shrunk),
        ('rewire', {'remove_nodes':['design_audit'], 'add_edges':[['proposal','solver_builder']]}),
        ('shrink',{'remove_nodes':['solver_builder'],'add_edges':[['proposal','writer']]}),
    ]
    mode,edit=sequence[len(actions)]
    action=f'topology/{mode}'
    card=packet['actions'].get(action)
    assert card and card['topology_mode']==mode
    parent=yaml.safe_load(packet['parent_mas_yaml'])
    assert 'agents' in parent and 'execution' in parent and 'topology' in parent
    if mode=='expand':
        assert len(packet['parent_levels'])==4
        bad=deepcopy(edit)
        bad['add_nodes'][0]['evidence_id']='attempt_000/node/proposal'
        try:
            evolution.prediction(dict(action=action,evidence_id=card['parent']+'/receipt',
                local_test='all_handoffs_full',expected=True,score_direction='up',
                rationale='Probe evidence mismatch',topology=bad),packet)
        except ValueError as exc:
            assert 'chosen model' in str(exc)
        else:
            raise AssertionError('Mismatched expansion evidence')
    assert packet['recent_handoffs'] and packet['memory']['attempts']>=1
    actions.append(edit)
    response=json.dumps(dict(action=action,evidence_id=card['parent']+'/receipt',local_test='all_handoffs_full',
                             expected=True,score_direction='up',rationale='Coverage mismatch',topology=edit,
                             tradeoff='Keep would miss this test'))
    with patch.object(evolution,'complete',return_value=SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=response))])):
        return evolution.choose(packet)

def research(packet):
    return json.dumps(dict(parent=next(iter(packet["parents"])),target="module",strategy="refine",rejected_route="rewrite costs more",mechanism="vary parameter",measure="score",falsifier="lower score",check="compare",evidence="leading score"))

from core.evaluation import contract
with TemporaryDirectory() as temp, patch.object(contract,'probe',return_value={'status':'passed','detail':'fixture'}), patch.object(worker,'execute',generate), \
        patch.dict(worker.EVALUATORS,{'bbo':assess}), \
        patch.object(worker,'record',lambda root,label,mode:observation.record(root,label,mode,lambda packet:{})), \
        patch.object(evolution,'plan',lambda root:original_plan(root,simulated_selector,researcher=research)):
    run=Path(temp)/'bbo'
    assert worker.run(run,1,'fixture','fixture',task='bbo')
    assert observation.read(run/'run.json')['valid_versions']==6
    from core.cli.verify import verify
    verify(run)
    assert observation.read(run/'attempt_004/result.json')['terminal_node']=='writer'
    assert 'agent_solver_builder.json' in os.listdir(run/'attempt_004')
    assert len(actions)==5
    assert [e['topology_mode'] for e in observation.rows(run/'events.jsonl') if e['event']=='proposed']==['rewire','expand','shrink','rewire','shrink']
    assert all(e['local_prediction_met'] for e in observation.rows(run/'events.jsonl') if e['event']=='prediction_assessed')

    from core.experience.rolling import replay
    from core.search.protocol import sha
    for folder in sorted(run.glob('attempt_*')):
        result=observation.read(folder/'result.json')
        n=result['history_through']
        payload=(json.dumps(replay(run,n),ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode() if n else b''
        assert sha((folder/'history_index.json').read_bytes()+b'\0'+payload)==result['history_sha256']
        for item in ('selfcheck.json','mas_summary.json','aggregator_response.txt','history_summary.json','experiment.json'):
            assert not (folder/item).exists()
    print('REPLAY_OK exact history hashes')
print('TOPOLOGY_OK multi-node add/delete, terminal preservation, rewiring, validation, end-to-end six-version smoke')

from core.experience.rolling import compact_messages, bounded
from core.search.experiments import bodies, implementation
from core.cli import run as cli
from core.runtime.qualification import verify_setup
from contextlib import redirect_stdout
from io import StringIO

verify_setup()
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    with patch.object(cli,'TMP',root),patch.object(cli,'load_experiment'),patch.object(cli,'starter',return_value='mock'),patch.object(cli,'verify_setup'),patch.object(cli,'settings',return_value='mock'),patch('sys.argv',['run','check','--num','6','--task','bbo']):
        cli.main()
        assert [p.name for p in root.iterdir()]==['train-bbo-06-ready.json']
    folder=root/'attempt_002'
    old=root/'attempt_001'
    old.mkdir()
    folder.mkdir()
    (old/'candidate_solver.py').write_text('def f():\n    return 0\n')
    candidate=folder/'candidate_solver.py'
    candidate.write_text('def f():\n    return 1\n')
    exp={'target':'f','parent':old.name}
    (folder/'experiment.json').write_text(json.dumps(exp))
    script=contract.sampled_script('bbo',candidate,"exec(compile('def f():\\n    return 1\\nf()', '/app/methods/main/solver.py','exec'))")
    with redirect_stdout(StringIO()) as captured:
        exec(script,{})
    detail=captured.getvalue()
    assert 'SAMPLED_CHANGED_LINES 1 1' in detail
    (folder/'contract.json').write_text(json.dumps(dict(status='passed',detail=detail,source_sha256=observation.sha(candidate.read_bytes()))))
    status=implementation(folder,old.name,{'experiment':exp},dict(valid=True,counted=True))
    assert status['scope']=='target_changed' and status['sampled_lines']['hit']==1 and status['behavior_verified'] is None
    candidate.write_text('def f():\n    return 0 # no change\n')
    assert bodies(candidate)==bodies(old/'candidate_solver.py')
    assert implementation(folder,old.name,{'experiment':exp},dict(valid=True,counted=True))['scope']=='target_unchanged'

msgs=[dict(role='system',content='system'),dict(role='user',content='objective')]+[dict(role='user',content=str(i)*2000) for i in range(16)]
short=compact_messages(msgs,13000)
assert len(short)<len(msgs) and short[:2]==msgs[:2] and short[-3:]==msgs[-3:]
assert len(json.dumps(bounded(dict(trials=['x'*3000]*9))))<=12000
print('RESEARCH_OK receipt, compact context, scoped AST and isolated line sample')

# Literal action keys remove the old keep/alternative code collision.
packet=dict(actions={'keep':dict(kind='keep',parent='attempt_000'),
                     'prompt/custom':dict(kind='prompt',parent='attempt_000',nodes=['proposal','writer'])},
            evidence={'attempt_000/receipt':{}},tests={'all_handoffs_full':'delivery'})
choice=dict(action='KEEP',evidence_id='attempt_000/receipt',local_test='all_handoffs_full',
            expected=True,score_direction='flat',rationale='No delivery issue observed',
            tradeoff='prompt/custom lacks a concrete failure to address')
assert evolution.review_answer(choice,packet)['action']=='keep'
multi=dict(choice,action='prompt/custom',prompts={'proposal':'Verify a boundary','writer':'Probe before submission'})
assert len(evolution.review_answer(multi,packet)['prompts'])==2
for bad in [dict(choice,evidence_id='missing'),dict(choice,tradeoff=''),dict(multi,topology={'add_nodes':[]})]:
    try:
        evolution.review_answer(bad,packet)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid review accepted')
with patch.object(evolution,'selector_request',side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='not json'))]),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(choice)))])]) as transport:
    assert evolution.choose(packet)['action']=='keep'
    assert transport.call_count==2

from vendor.agent_engine.src.tools.research import make_tool
with TemporaryDirectory() as temp:
    folder=Path(temp)/'attempt_001'
    folder.mkdir()
    context=make_tool('research_read_context',folder,'writer',worker.TRAIN_TASKS['bbo'],'bbo','writer')
    (context.scratch/'candidate.py').write_text('x'*24000+'end')
    assert 'next_item=candidate.py/24000' in context.forward('candidate.py')
    assert context.forward('candidate.py/24000')=='end'
    old=folder.parent/'attempt_000'
    old.mkdir()
    (old/'candidate_solver.py').write_text('x'*6100)
    (folder/'history_index.json').write_text(json.dumps([dict(label=old.name,artifacts={'source':'candidate_solver.py'})]))
    history=make_tool('research_read_history',folder,'writer',worker.TRAIN_TASKS['bbo'],'bbo','writer')
    item=json.loads(history.forward('attempt_000/source'))['next_item']
    assert len(json.loads(history.forward(item))['text'])==100
    assert 'completed labels' in history.forward('attempt_001/proposal/writer')
print('REVIEW_OK named actions, repair, multi-slot edits, evidence, pagination')

from core.cli.configure import repair_ustc_quote, probe
from core.search.experiments import edit_sample, sketch
from core.runtime.providers import model_pool
with TemporaryDirectory() as t:
    env=Path(t)/'experiment.env'
    env.write_text("USTC_API_KEY='dummy\nUSTC_MODELS='example'\n")
    repair_ustc_quote(env)
    repair_ustc_quote(env)
    assert env.read_text()=="USTC_API_KEY='dummy'\nUSTC_MODELS='example'\n"
    before=Path(t)/'before.py'
    after=Path(t)/'after.py'
    before.write_text('def search():\n    samples=min(3, n)\n    return samples\n')
    after.write_text(before.read_text().replace('3','4'))
    assert 'search | samples = min(3, n)' in sketch(before)
    assert edit_sample(before,after,'search')[0]['after']==['samples = min(4, n)']
with patch.dict(os.environ,{'MODEL_POOL':'router/a,router/b,router/c','OPENROUTER_MODELS':'router/a,router/b,router/c'}):
    with patch('vendor.agent_engine.src.models.model.OpenAIModel._call_openai_api',return_value='OK') as api:
        probe(model_pool(),'openrouter')
        assert api.call_count==3
print('PROVIDER_OK offline probes, settings repair and edit sample')

from core.evaluation.selection import unresolved
clock=dict(timing_sensitive=True,repeat_decisions=True,tie_band=0)
assert unresolved(dict(score=-119.5,spread=19,samples=2),dict(score=-113.5,spread=7,samples=2),clock)
assert not unresolved(dict(score=-125,spread=0,samples=2),dict(score=-113.5,spread=7,samples=2),clock)
assert unresolved(dict(score=-110,spread=0,samples=1),dict(score=-125,spread=0,samples=2),clock)

os.environ['MAS_EXPLORATION_TRIALS']='2'
def pressure_fixture(config,root,task,folder,history):
    generate(config,root,task,folder,history)
    with (folder/'nodes.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(event='node_step_limit',node='writer'))+'\n')

def test_review(packet):
    if packet['allocation']['reserved']:
        assert 'keep' not in packet['actions']
        assert any(a.startswith('model/') for a in packet['actions'])
        return dict(action='prompt/custom',prompts={'writer':'Test input boundaries and finish early '+str(packet['attempt_count'])},
                    evidence_id=packet['selected_parent']+'/receipt',local_test='no_step_limit',
                    expected=True,score_direction='up',rationale='test repeated exhaustion')
    action='keep'
    return dict(action=action,evidence_id=packet['actions'][action]['parent']+'/receipt',
                local_test='no_step_limit',expected=True,score_direction='up',rationale='test repeated exhaustion')

with TemporaryDirectory() as temp, patch.object(contract,'probe',return_value={'status':'passed','detail':'fixture'}), patch.object(worker,'execute',pressure_fixture),         patch.dict(worker.EVALUATORS,{'bbo':assess}),         patch.object(worker,'record',lambda root,label,mode:observation.record(root,label,mode,lambda packet:{})),         patch.object(evolution,'plan',lambda root:original_plan(root,test_review,researcher=research)):
    run=Path(temp)/'bbo'
    assert worker.run(run,9,'fixture','fixture',task='bbo')
    ledger=observation.rows(run/'events.jsonl')
    pairs=[x for x in ledger if x['event']=='matched_regeneration']
    assert len(pairs)==1 and pairs[0]['matched_history']
    import csv
    with (run.parent/'results.csv').open() as f:
        report=next(csv.DictReader(f))
    assert report['mas_mutations']=='2' and report['mas_controls']=='1' and report['mas_keeps']=='2'
    assert float(report['public_last_initial_eval'])==float(report['public_best_initial_eval'])==0.5
    assert sum(x['event']=='mas_review' and x['allocation']['reserved'] for x in ledger)==2
    assert any(x['event']=='proposed' and x['kind']=='keep' for x in ledger)
    assert len(list((run/'input').glob('*.yaml')))==1
    for name in ('parallel_proposals',):
        doc=yaml.safe_load((run/'input'/(name+'.yaml')).read_text())
        assert len({node['model_id'] for node in doc['agents'].values()})==2
    assert observation.read(run/'run.json')['valid_versions']==6
    from core.cli.verify import verify
    verify(run)
    assert replay(run,6)==bounded(observation.read(run/'run_memory.json'))
print('PAIR_OK same history, challenger, timing uncertainty')

for name,script in contract.PROBES.items():
    compile(script,name,'exec')
from core.search import protocol as frozen_policy
make_default=frozen_policy.make_protocol
os.environ['MAS_POLICY']='fixed'
def timing_fixture(*args,**kwargs):
    return dict(make_default(*args,**kwargs),timing_sensitive=True,repeat_decisions=True)

with TemporaryDirectory() as temp, patch.object(contract,'probe',return_value={'status':'passed','detail':'fixture'}), patch.object(worker,'execute',generate),         patch.dict(worker.EVALUATORS,{'bbo':assess}),         patch.object(worker,'record',lambda root,label,mode:observation.record(root,label,mode,lambda packet:{})),         patch.object(frozen_policy,'make_protocol',timing_fixture),         patch.object(evolution,'plan',lambda root:original_plan(root,test_review,researcher=research)):
    run=Path(temp)/'bbo'
    assert worker.run(run,10,'fixture','fixture',task='bbo')
    ranking=observation.read(run/'public_selection.json')['ranking']
    assert len(ranking)==6 and all(len(i['sample_scores'])==3 for i in ranking)
    assert all(i['kind']=='keep' for i in observation.rows(run/'events.jsonl') if i['event']=='proposed')
print('TIMING_OK one decision recheck per solver plus final review')

from core.cli.configure import enable_search
with TemporaryDirectory() as temp:
    path=Path(temp)/'experiment.env'
    path.write_text('MAS_EXPLORATION_TRIALS=1\nPRIVATE_VALUE="stay"\n')
    enable_search(path)
    first=path.read_bytes()
    enable_search(path)
    assert path.read_bytes()==first and dotenv_values(path)['PRIVATE_VALUE']=='stay'
    assert dotenv_values(path)['MAS_EXPLORATION_TRIALS']=='1'

from vendor.agent_engine.src.tools.research import FACTORIES, describe_access, candidate_was_written
assert set(FACTORIES)==TOOLS==set(describe_access('bbo','writer','writer',[])['tools'])
assert len(TOOLS)==11
for field,bad in [('model_id','bogus:missing'),('model_reason',''),('evidence_id','')]:
    invalid=deepcopy(expanded)
    invalid['add_nodes'][0][field]=bad
    try:
        compile_edit(cfg,'expand',invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(field)
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    folder=root/'attempt_001'
    folder.mkdir()
    tools={k:make_tool(k,folder,'writer',worker.TRAIN_TASKS['bbo'],'bbo','writer') for k in TOOLS}
    src='a=1\nb=1\n'
    folder.joinpath('tool_workspace/writer/candidate.py').write_text(src)
    prior=root/'attempt_000'
    prior.mkdir()
    (prior/'candidate_solver.py').write_text(src)
    (folder/'experiment.json').write_text(json.dumps({'parent':prior.name}))
    (folder/'history_index.json').write_text(json.dumps([dict(label=prior.name,valid=True,artifacts={'source':'candidate_solver.py'})]))
    assert tools['research_read_context'].forward('starter.py')
    assert tools['research_find'].forward('../outside','x').startswith('DENIED')
    assert tools['research_find'].forward('candidate.py','a=').startswith('1: a=1')
    assert tools['research_edit_candidate'].forward('1','2').startswith('NOT_UNIQUE')
    assert tools['research_diff'].forward('candidate.py')=='NO_CHANGES'
    assert tools['research_edit_candidate'].forward('a=1','a=2').startswith('WROTE')
    assert '+a=2' in tools['research_diff'].forward('candidate.py')
    assert candidate_was_written(folder,'writer',sha(b'a=2\nb=1\n'))
    assert not candidate_was_written(folder,'proposal',sha(b'a=2\nb=1\n'))
    assert (prior/'candidate_solver.py').read_text()==src
print('TOOLS_OK eleven tools, local edits, parent diff, isolated write receipts')
from core.runtime.generation import execute
with TemporaryDirectory() as temp:
    folder=Path(temp)
    (folder/'config.yaml').write_text(yaml.safe_dump(cfg))
    (folder/'history_index.json').write_text('[]')
    assert execute(folder/'config.yaml',worker.TRAIN_TASKS['bbo'],'bbo',folder,[],dry_run=True)['terminal']=='writer'
    graph_reader=make_tool('research_read_context',folder,'review',worker.TRAIN_TASKS['graph'],'graph','writer')
    assert 'def ' in graph_reader.forward('gc_lib.py')
    assert 'Use instruction.md' in graph_reader.forward('../gc_lib.py')
    events=observation.rows(folder/'nodes.jsonl')
    assert sum(i['event']=='handoff' and i['to_node']=='writer' for i in events)==3
    assert {i['from_node'] for i in events if i['event']=='handoff' and i['to_node']=='review'}=={'proposal','alternative'}
print('SEED_OK three levels, five reports and evidence-checked expansion')

from core.search.experiments import decision_object, parse_research
from core.runtime.requests import OutputMeter
assert 'research_probe_candidate' not in describe_access('graph','alternative','writer',[])['tools']
sample={'parents':{'attempt_000':{'symbols':['module']}}, 'history':{}}
assert parse_research('Here is my decision:\n```json\n'+research(sample)+'\n```',sample,1)[0]=='attempt_000'
for invalid in ('', '[]', '[{}]', '{} {}', '{"a":1,"a":2}', '{"a":{}'):
    try:
        decision_object(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError(invalid)
meter=OutputMeter(100)
assert meter.reserve(70)==70 and meter.reserve(60)==30
try:
    meter.reserve(1)
except RuntimeError:
    pass
else:
    raise AssertionError('Exceeded shared cap')
meter.settle(70,20)
meter.settle(30,None)
assert meter.snapshot()==dict(limit=100,charged=50,pending=0,available=50)

from vendor.agent_engine.src.agents.spec import AgentResult
from vendor.agent_engine.src.agents.runners.smolagents import SmolagentsRunner
def disconnected(self,agent,text,context):
    if agent.id!='writer':
        return AgentResult(agent_id=agent.id,content='advice',success=True)
    path=folder/'tool_workspace/writer/candidate.py'
    if commit:
        tool=make_tool('research_write_candidate',folder,'writer',worker.TRAIN_TASKS['bbo'],'bbo','writer')
        assert tool.forward(path.read_text()+'\n# report\n').startswith('WROTE')
    return AgentResult(agent_id='writer',content='',success=False,error='Connection error.',
                       metadata={'error_type':error_type})
import logging
previous_level=logging.root.manager.disable
logging.disable(logging.CRITICAL)
for commit,error_type,allowed in [(True,'APIConnectionError',True),(False,'APIConnectionError',False),
                                  (True,'AuthenticationError',False)]:
    with TemporaryDirectory() as temp, patch.object(SmolagentsRunner,'run',disconnected):
        folder=Path(temp)
        (folder/'config.yaml').write_text(yaml.safe_dump(cfg))
        (folder/'history_index.json').write_text('[]')
        try:
            execute(folder/'config.yaml',worker.TRAIN_TASKS['bbo'],'bbo',folder,[])
        except RuntimeError as exc:
            assert not allowed and 'Incomplete DAG' in str(exc)
        else:
            assert allowed and (folder/'candidate_solver.py').exists()
            assert any(i['event']=='node_recovered' for i in observation.rows(folder/'nodes.jsonl'))
logging.disable(previous_level)
print('RECOVERY_OK scoped writer recovery, JSON envelope, role permissions, pooled output budget')
