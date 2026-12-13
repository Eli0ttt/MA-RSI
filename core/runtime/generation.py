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
       'research_preflight','research_probe_candidate','research_find','research_edit_candidate','research_diff'}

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
  if set(a.tools)!=TOOLS or len(a.tools)!=len(TOOLS):raise ValueError(f'Expected the complete research tool set for {aid}')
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
  from vendor.agent_engine.src.tools.research import CATALOG, FACTORIES
  if set(CATALOG)!=TOOLS or set(FACTORIES)!=TOOLS:
   raise RuntimeError('Research tools do not match the configured runner')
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
 if not (output_dir/'history_index.json').is_file():
  raise ValueError('Missing run-local history index')
 experiment_file = output_dir/'experiment.json'
 experiment = json.loads(experiment_file.read_text()) if experiment_file.is_file() else None
 parent_source = None
 if experiment:
  parent = experiment['parent']
  if not re.fullmatch(r'attempt_\d+', parent) or not any(row['label']==parent and row['valid'] for row in history):
   raise ValueError('Experiment requires a verified same-run parent')
  parent_source = (output_dir.parent/parent/'candidate_solver.py').read_text(encoding='utf8')
 for aid in spec.agents:
  p=workspace/aid;p.mkdir(exist_ok=True)
  (p/'candidate.py').write_text(parent_source if parent_source is not None else starter)
 from core.runtime.requests import remaining_time
 import math
 remaining=remaining_time()
 budget=f'Approximate run seconds remaining at launch: {int(remaining)}. ' if math.isfinite(remaining) else ''
 prompt=(budget+'Form a falsifiable hypothesis, implement it, measure and report evidence. Public checks are proxies. '
         'Avoid adapting to public identifiers. Preserve a working fallback. Budget includes all agents, checks and final review. '
         'Respect each evaluator sublimit and leave time for returning the result. '
         f'Official RSI-Exam {task} research instruction:\n{instruction}\n'
         "Read research_read_history(item='summary') when available for the current run memory. "
         'Use the run-local index for parent and recent attempt artifacts. '
         'Inspect candidate.py first. Use research_find for code locations and starter.py for the original public baseline.')

 if (output_dir.parent/'input/transfer_memory.json').is_file():
  from core.experience.transfer import selected_skills
  from core.search.protocol import read_protocol
  skills=selected_skills(output_dir.parent,read_protocol(output_dir.parent))
  if skills:
   prompt += '\nTransferable procedures, conditional advice only: '+json.dumps(skills,ensure_ascii=False)

 lock = threading.Lock()
 def node_event(kind, **fields):
  with lock, (output_dir/'nodes.jsonl').open('a',encoding='utf8') as stream:
   stream.write(json.dumps(dict(event=kind,attempt_id=output_dir.name,time_ns=time.time_ns(),**fields),ensure_ascii=False)+'\n')
 prompt += ('\nFollow the runner tool access manifest for this agent and phase. '
            'An empty history is expected at startup.')
 if not experiment:
  prompt += ('\nRead the starter and task contract. Compare a straightforward baseline with a '
             'structurally different method. Choose a competitive complete method now. Use the '
             'metric, resource constraints and generalization risks to justify the choice.')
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
 if experiment:
  if experiment.get('strategy')=='redesign':
   prompt += ('\nA replacement algorithm is authorized. Retain the interface and resource limits. '
              'The parent remains in the archive. Replace obsolete internals as necessary.')
  prompt += ('\nPublic experiment for this attempt: '+json.dumps(experiment,ensure_ascii=False)
             +' Each private draft starts from the registered parent. The writer must explicitly commit a complete candidate. For a refinement preserve unrelated behavior '
              'and state the exact intended mechanism, its public measurement and what would falsify it. '
              'Before writing, compare the planned old value with the actual parent, including callers. '
              'Implement the registered mechanism first. Reject incompatible upstream alternatives. '
              'If already applied or infeasible, identify the discrepancy explicitly. Report the actual '
              'before/after edit and any deviations. Retaining MAS still requires a solver experiment. '
              'Check the changed branch is reachable and account for consumed and unused budget. '
              'The writer should probe the final written bytes. Report unsupported checks as unknown. '
              'A contract pass alone does not demonstrate the hypothesis.')
 if task=='graph':
  prompt += ('\nThe fifth argument of gc_lib.reference_tabucol is a relative duration in seconds. '
             'Compute remaining time as deadline minus monotonic now. Never pass the deadline itself.')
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
  if not (output_dir/'tool_audit.jsonl').is_file():
   return None
  path = workspace/terminal/'candidate.py'
  if not path.is_file() or path.is_symlink():
   return None
  from vendor.agent_engine.src.tools.research import candidate_was_written
  data = path.read_bytes()
  if not candidate_was_written(output_dir,terminal,hashlib.sha256(data).hexdigest()):
   return None
  source = data.decode('utf8')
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
    allowance=min(10500,max(512,21000//max(1,len(reports))))
    excerpt=body if len(body)<=allowance else body[:allowance*2//3]+' [omitted] '+body[-(allowance//3-16):]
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
    duty = f'Node {agent.id}, role {agent.role}. '+agent.prompt + '\nRunner tool access for this agent and phase:\n' + json.dumps(access,ensure_ascii=False)
    from core.runtime.requests import budget_snapshot
    remaining_tokens=budget_snapshot()
    if remaining_tokens:
     duty += '\nShared output budget across all agents and remaining versions: '+json.dumps(remaining_tokens)
    if delivered:
     duty += '\nCite these inline reports directly, never request their IDs through history: '+', '.join(f'[ref:{item}]' for item in delivered)
    if agent.id==terminal:
     duty += (' Commit early via research_edit_candidate for precise changes or research_write_candidate for rewrites. Compare research_diff before preflight. '
              'Do not leave the only copy in the final chat response. The seeded draft is not your submission. '
              'Write it with the tool before preflight or probing. '
              'Write any fixes back to candidate.py and finish with a short report. '
              'The runner runs the official selfcheck. '
              'For implemented advice, cite both [ref:DELIVERY_ID] and [use:DELIVERY_ID] and quote the exact implemented line.')
     duty += ' For a revision, change one algorithmic mechanism and state where it changes, what the public check should show, and what would falsify it.'
     from core.evaluation.contract import PROBES
     if task in PROBES:
      duty += (' After preflight, use one research_probe_candidate call to check concrete runtime errors '
               'before finishing. If the probe fails, fix the reported issue and commit the corrected file. '
               'A passing probe covers only the sampled public cases.')
    else:
     duty += ' You are not the final writer. Do not spend repeated steps drafting the entire solver. Finish with final_answer within 6 model calls if possible. Give a report under 2500 characters, no full solver. Never retry denied tools. Finish once it contains a concrete recommendation and a check.'
    duty += (' Use [history:attempt_NNN/key] for indexed historical material. '
             'Reserve [ref:...] for the listed incoming reports of this attempt only. '
             'For each incoming report cite its ID and name one suggestion you accepted or rejected and why.')
    task_prompt = duty+'\n'+text
    result=self.delegate.run(agent,task_prompt,context)
   hit_limit = result.metadata.get('max_steps_reached', False)
   if hit_limit:
    node_event('node_step_limit',node=agent.id,max_steps=result.metadata['max_steps'])
   timed_out = (result.metadata.get('error_type') in ('APITimeoutError', 'TimeoutError')
                or 'timed out' in (result.error or '').lower())
   disconnected = result.metadata.get('error_type')=='APIConnectionError'
   if (agent.id==terminal and not result.success and (timed_out or hit_limit or disconnected)
       and written_candidate() is not None):
    reason = 'step_limit' if hit_limit else ('request_timeout' if timed_out else 'connection_error')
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
   for item in dict.fromkeys(re.findall(r'\[history:([^]\s]+)\]',body)):
    node_event('history_reference',node=agent.id,artifact=item,
               indexed=any(item in {row['label']+'/'+k for k in row['artifacts']} for row in history))
   for item in dict.fromkeys(re.findall(r'\[ref:([^]\s]+)\]',body)):
    node_event('downstream_reference',node=agent.id,delivery_id=item,verified=item in delivered)
   node_event('node_end',node=agent.id,success=result.success,report=report,
              error_type=result.metadata.get('error_type'),error=(result.error or '')[:360] or None)
   if not result.success:failures.append({'agent':agent.id,'error':result.error})
   return result
 final,metadata=MasRuntime(spec, RoleRunner()).run(prompt)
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
 return result
