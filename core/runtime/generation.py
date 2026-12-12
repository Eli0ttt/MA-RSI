"""Task-aware adapter at EvoMAS's native DAG/SmolagentsRunner boundary."""
from __future__ import annotations
import ast
import hashlib
import json
import re
import sys
import threading
import time
from pathlib import Path
import yaml
from core.evaluation.public import static_gate, ENTRY
from core.runtime.providers import model_pool as experiment_pool, resolve, seed_model

TOOLS={'research_read_context','research_read_public','research_read_feedback',
       'research_read_trace','research_read_history','research_write_candidate',
       'research_preflight','research_probe_candidate'}

def validate_yaml(source, model_pool=None):
 from vendor.agent_engine.src.mas.spec import MasSpec
 models={*experiment_pool(),seed_model()} if model_pool is None else set(model_pool)
 spec=MasSpec(**yaml.safe_load(source))
 if spec.backend!='smolagents':raise ValueError('Requires native smolagents backend')
 agents=spec.agents
 if not agents:raise ValueError('Empty agents')
 levels=spec.get_execution_levels()
 if sorted(a for level in levels for a in level)!=sorted(agents):raise ValueError('Cyclic/missing agent')
 graph=spec.topology.reports_to
 if any(a not in agents or any(t not in agents for t in ts) for a,ts in graph.items()):
  raise ValueError('Unknown agent in DAG')
 if any(a in ts or len(ts)!=len(set(ts)) for a,ts in graph.items()):
  raise ValueError('Invalid self-edge or duplicate DAG edge')
 terminal=[a for a in agents if not graph.get(a)]
 if len(terminal)!=1 or levels[-1]!=terminal:raise ValueError('Need exactly one terminal agent')
 for aid,a in agents.items():
  if a.id!=aid or a.agent_type!='CodeAgent' or resolve(a.model_id).id not in models or a.backend not in (None, 'smolagents'):
   raise ValueError(f'Invalid role/model for {aid}')
  if set(a.tools)!=TOOLS or len(a.tools)!=len(TOOLS):raise ValueError(f'Expected all eight research tools for {aid}')
  if not a.prompt.strip():raise ValueError(f'Empty prompt for {aid}')
 return spec,terminal[0]

def extract(source,task):
 blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',source,re.I|re.S)
 for part in sorted(blocks,key=len,reverse=True)+[source]:
  try:static_gate(task,part.strip())
  except (SyntaxError,ValueError):
   try:tree=ast.parse(part)
   except SyntaxError:continue
   embedded=[n.value.value for n in tree.body if isinstance(n,ast.Assign)
             and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
             and n.targets[0].id.startswith('solver_code')
             and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)]
   valid=[]
   for candidate in embedded:
    try:static_gate(task,candidate);valid.append(candidate)
    except (SyntaxError,ValueError):pass
   if len(valid)==1:return valid[0].strip()+'\n'
   continue
  return part.strip()+'\n'
 raise ValueError('No complete candidate for this task in terminal report')

def require_research_backend():
 """Reject an unusable worker interpreter before selecting expensive parents."""
 from importlib import metadata
 try:
  from smolagents import CodeAgent, Tool, ToolCallingAgent, ChatMessage, MessageRole
  from smolagents.models import TokenUsage
  from vendor.agent_engine.src.agents.runners.smolagents import SMOLAGENTS_AVAILABLE
  if not all((CodeAgent,Tool,ToolCallingAgent,ChatMessage,MessageRole,TokenUsage)) or not SMOLAGENTS_AVAILABLE:
   raise ImportError('CodeAgent runner unavailable')
  from vendor.agent_engine.src.tools.research import CATALOG
 except ImportError as exc:
  raise RuntimeError(f'Research backend unavailable under {sys.executable}: {exc}. '
                     'Install smolagents==1.26.0 in this Python environment.') from exc
 return metadata.version('smolagents')

def execute(config_path,task_root,task,output_dir,history,dry_run=False):
 from vendor.agent_engine.src.agents.spec import AgentResult
 from vendor.agent_engine.src.mas import MasRuntime
 if not dry_run:
  from vendor.agent_engine.src.agents.runners.smolagents import SmolagentsRunner
  from vendor.agent_engine.src.tools.research import describe_access
 spec,terminal=validate_yaml(config_path.read_text(encoding='utf8'))
 output_dir.mkdir(parents=True,exist_ok=True)
 workspace=output_dir/'tool_workspace';workspace.mkdir(exist_ok=True)
 artifact=ENTRY.get(task,'solver.py')
 starter=(task_root/'environment/methods/main'/artifact).read_text(encoding='utf8')
 instruction=(task_root/'instruction.md').read_text(encoding='utf8')
 (workspace/'instruction.md').write_text(instruction)
 if not (output_dir/'history_index.json').is_file():
  raise ValueError('Missing run-local history index')
 for aid in spec.agents:
  p=workspace/aid;p.mkdir(exist_ok=True)
  (p/'candidate.py').write_text(starter)
 # One official starter per new task/session; previous-run solver never appears here.
 prompt=(f'Official RSI-Exam {task} research instruction:\n{instruction}\n'
         'Read research_read_history(item=\'summary\') when available for the current run memory. '
         'Use the run-local index for parent and recent attempt artifacts. '
         'Read your own candidate.py to inspect the official starter.')

 lock = threading.Lock()
 def node_event(kind, **fields):
  with lock, (output_dir/'nodes.jsonl').open('a',encoding='utf8') as stream:
   stream.write(json.dumps(dict(event=kind,attempt_id=output_dir.name,time_ns=time.time_ns(),**fields),ensure_ascii=False)+'\n')
 prompt += ('\nFollow the runner tool access manifest for this agent and phase. '
            'An empty history is expected at startup. The current work area starts with the official starter.')
 if task in ('bbo','inventory'):
  prompt += ('\nThe evaluator may shorten the last batch. Make tell() handle the actual '
             'number of rows in X and y, including a single row. Check that ask() before the '
             'first tell() uses initialized state and that all returned points are finite and in bounds.')
 if task=='bbo':
  prompt += ('\nCompare changes in early-query anytime quality and final quality separately. '
             'Keep the unit of stagnation and restart counters consistent with the update schedule.')
 if task=='inventory':
  prompt += ('\nIf you use math.erf, pass a scalar; use elementwise evaluation or a tested '
             'array approximation for vector inputs. Preserve partial-generation and leftover observation '
             'accounting across ask/tell calls.')
 if task=='graph':
  prompt += ('\nReturn a complete legal coloring even when search is interrupted. All restarts and repairs '
             'share the per-graph deadline. Check incremental conflict counts against full recomputation.')
 if task=='game2048':
  prompt += ('\nBound expansions before enabling deeper searches. Keep a completed legal fallback move '
             'before expansion. A faster version should preserve moves on comparison boards unless '
             'changing policy behavior is the stated experiment.')
  prompt += ('\nThe official starter imports the game harness for development. '
             'Deliver a standalone policy.py that implements any required move logic using only Python stdlib. '
             'The runner records the experiment history and stages the complete methods tree.')
 elif task=='cxr':
  prompt += ('\nDeliver a standalone solver.py. Use only cases, resources and seed to make the predictions. '
             'Check the unknown-site fallback and preserve the shared review budget across all sites.')
 failures=[]

 def written_candidate():
  audit=output_dir/'tool_audit.jsonl'
  if audit.is_file():
   writes=(json.loads(line) for line in audit.read_text().splitlines())
   if any(x['agent']==terminal and x['tool']=='research_write_candidate' and x['success'] for x in writes):
    source=(workspace/terminal/'candidate.py').read_text()
    try:
     static_gate(task,source)
    except (SyntaxError,ValueError):
     return None
    return source

 class RoleRunner:
  def __init__(self):
   self.delegate=SmolagentsRunner(output_dir,task_root,task,terminal) if not dry_run else None
  def run(self,agent,text,context=None):
   dependencies=spec.topology.get_dependencies(agent.id)
   blocked=[key for key in dependencies if any(failure['agent']==key for failure in failures)]
   if blocked:
    error='Upstream node failed: '+', '.join(blocked)
    failures.append({'agent':agent.id,'error':error})
    node_event('node_skipped',node=agent.id,upstream=blocked,reason='failed_dependency')
    return AgentResult(agent_id=agent.id,content='',success=False,error=error)
   reports={key:context['reports'][key] for key in dependencies}
   # Compose the exact handoff here; the backend receives no global context.
   print(f'{output_dir.name} node_start={agent.id} model={agent.model_id}',flush=True)
   node_event('node_start',node=agent.id,model_id=agent.model_id,role=agent.role,
              prompt_sha256=hashlib.sha256(agent.prompt.encode()).hexdigest())
   delivered={}
   for key,report in reports.items():
    body=str(report)
    excerpt=body[:7000]
    item=f'{output_dir.name}/{key}/{agent.id}'
    delivered[item]=key
    text += f'\n--- {item} ---\n{excerpt}\n'
    node_event('handoff',delivery_id=item,from_node=key,to_node=agent.id,text=excerpt,
               payload_sha256=hashlib.sha256(excerpt.encode()).hexdigest(),
               source_chars=len(body),delivered_chars=len(excerpt),truncated=len(body)>len(excerpt))
   context=None
   if dry_run:
    content=('```python\n'+starter+'\n```') if agent.id==terminal else f'Mock report by {agent.id}'
    result=AgentResult(agent_id=agent.id,content=content,success=True)
   else:
    access=describe_access(task,agent.id,terminal,history)
    node_event('tool_access',node=agent.id,phase=access['phase'],tools=list(access['tools']))
    duty = agent.prompt + '\nRunner tool access for this agent and phase:\n' + json.dumps(access,ensure_ascii=False)
    if delivered:
     duty += '\nExact delivered IDs for citations: '+', '.join(f'[ref:{item}]' for item in delivered)
    if agent.id==terminal:
     duty += (' Make your first complete implementation an early research_write_candidate call. '
              'Do not leave the only copy in the final chat response. Run preflight on the committed file. '
              'Write any fixes back to candidate.py and finish with a short report. '
              'The runner runs the official selfcheck. '
              'For implemented advice, cite both [ref:DELIVERY_ID] and [use:DELIVERY_ID] and quote the exact implemented line.')
     duty += ' For a revision, change one algorithmic mechanism and state where it changes, what the public check should show, and what would falsify it.'
     if task in ('bbo','inventory'):
      duty += (' After preflight, use one research_probe_candidate call to check concrete runtime errors '
               'before finishing. If the probe fails, fix the reported issue and commit the corrected file. '
               'A passing probe covers only the sampled public cases.')
    else:
     duty += ' Send a short actionable report downstream. Finish once it contains a concrete recommendation and a check.'
    duty += (' When relying on upstream material, cite its exact delivery ID as '
             '[ref:DELIVERY_ID] and state the source location or intended implementation change.')
    task_prompt = duty+'\n'+text
    result=self.delegate.run(agent,task_prompt,context)
   hit_limit = result.metadata.get('max_steps_reached', False)
   if hit_limit:
    node_event('node_step_limit',node=agent.id,max_steps=result.metadata['max_steps'])
   timed_out = (result.metadata.get('error_type') in ('APITimeoutError', 'TimeoutError')
                or 'timed out' in (result.error or '').lower())
   if (agent.id==terminal and not result.success and (timed_out or hit_limit)
       and written_candidate() is not None):
    reason = 'step_limit' if hit_limit else 'request_timeout'
    node_event('node_recovered',node=agent.id,reason='audited_write_before_'+reason)
    result=AgentResult(agent_id=agent.id,content='Complete candidate committed before '+reason+'.',
                       success=True,metadata=result.metadata)
   (output_dir/f'agent_{agent.id}.json').write_text(json.dumps({
    'content':result.content,'success':result.success,'error':result.error,
    'metadata':result.metadata},ensure_ascii=False,default=str))
   body=str(result.content)
   report=f'agent_{agent.id}.json'
   node_event('node_output',node=agent.id,report=report,chars=len(body),
              requests=result.metadata.get('requests',0),
              sha256=hashlib.sha256(body.encode()).hexdigest())
   for item in dict.fromkeys(re.findall(r'\[ref:([^]\s]+)\]',body)):
    node_event('downstream_reference',node=agent.id,delivery_id=item,verified=item in delivered)
   node_event('node_end',node=agent.id,success=result.success,report=report,
              error_type=result.metadata.get('error_type'),error=(result.error or '')[:360] or None)
   if not result.success:failures.append({'agent':agent.id,'error':result.error})
   return result
 final,metadata=MasRuntime(spec, RoleRunner()).run(prompt)
 (output_dir/'aggregator_response.txt').write_text(final)
 if failures:
  (output_dir/'agent_failures.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2))
 if (failures or any(not (output_dir/f'agent_{aid}.json').exists() for aid in spec.agents)):
  raise RuntimeError(f'Incomplete DAG execution: {str(failures)[:700]}')
 source=written_candidate()
 if source is None:
  source=extract(final,task)
  origin='terminal_report'
 else:
  origin='terminal_writer'
 target=output_dir/'candidate_solver.py'
 target.write_text(source,encoding='utf8')
 result={'metadata':metadata,'candidate_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
         'source':origin,'terminal':terminal,
         'agent_failures':failures,
         'configured_tools':{k:list(v.tools) for k,v in spec.agents.items()}}
 (output_dir/'mas_summary.json').write_text(json.dumps(result,indent=2,default=str))
 return result
