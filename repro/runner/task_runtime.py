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
from task_visible import static_gate, ENTRY

MODELS={'openai:'+name.strip() for name in __import__('os').environ['MODEL_POOL'].split(',')}
TOOLS={'research_read_context','research_read_public','research_read_feedback',
       'research_read_trace','research_read_history','research_write_candidate',
       'research_preflight','research_probe_candidate'}

def validate_yaml(source, model_pool=None):
 from src.mas.spec import MasSpec
 models=MODELS if model_pool is None else set(model_pool)
 spec=MasSpec(**yaml.safe_load(source))
 if spec.backend!='smolagents':raise ValueError('Requires native smolagents backend')
 agents=spec.agents
 if not agents:raise ValueError('Empty agents')
 levels=spec.get_execution_levels()
 if sorted(a for level in levels for a in level)!=sorted(agents):raise ValueError('Cyclic/missing agent')
 graph=spec.topology.reports_to
 if any(a not in agents or any(t not in agents for t in ts) for a,ts in graph.items()):
  raise ValueError('Unknown agent in DAG')
 terminal=[a for a in agents if not graph.get(a)]
 if len(terminal)!=1 or levels[-1]!=terminal:raise ValueError('Need exactly one terminal agent')
 for aid,a in agents.items():
  if a.id!=aid or a.agent_type!='CodeAgent' or a.model_id not in models:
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
  from src.agents.runners.smolagents import SMOLAGENTS_AVAILABLE
  if not all((CodeAgent,Tool,ToolCallingAgent,ChatMessage,MessageRole,TokenUsage)) or not SMOLAGENTS_AVAILABLE:
   raise ImportError('CodeAgent runner unavailable')
  from src.tools.subset_generation import CATALOG
 except ImportError as exc:
  raise RuntimeError(f'Research backend unavailable under {sys.executable}: {exc}. '
                     'Install smolagents==1.26.0 in this Python environment.') from exc
 return metadata.version('smolagents')

def execute(config_path,task_root,task,output_dir,history,dry_run=False):
 from src.agents.spec import AgentResult
 from src.mas import runtime as runtime_mod
 if not dry_run:
  from src.agents.runners.smolagents import SmolagentsRunner
 if not dry_run:
  from src.tools.subset_generation import CATALOG
 else: CATALOG={}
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
         f'The starter below is the current task baseline for {artifact}, not a preceding task output.\n'
         f'```python\n{starter}\n```\n'
         'All earlier candidate results listed next are from THIS session only:\n'
         +json.dumps([{k:v for k,v in h.items() if k!='source'} for h in history],ensure_ascii=False)[-16000:])

 lock = threading.Lock()
 def node_event(kind, **fields):
  with lock, (output_dir/'nodes.jsonl').open('a',encoding='utf8') as stream:
   stream.write(json.dumps(dict(event=kind,time_ns=time.time_ns(),**fields),ensure_ascii=False)+'\n')
 prompt += ('\nUse research_read_history("index") for ALL completed attempts, including failures. '
            'Read a named artifact with label/field/offset, starting at 0. Follow next_offset to EOF. '
            'The current work area always starts with the official starter.')
 meta_file=output_dir.parent/'input/run.json'
 if meta_file.is_file():
  meta=json.loads(meta_file.read_text())
  if meta.get('group')=='formal_test':
   from test_process import context
   policy_file=meta_file.with_name('frozen_policy.json')
   extra=context(meta['arm'],meta['revision'],policy_file if policy_file.exists() else None,meta.get('policy_sha256'))
   if extra: prompt+='\n'+extra['history_recovery']
 failures=[]
 class RoleRunner:
  def __init__(self):
   self.delegate=SmolagentsRunner() if not dry_run else None
   if self.delegate:
    self.delegate.subset_tool_root=output_dir
    self.delegate.subset_task_root=task_root
    self.delegate.subset_task_name=task
  def run(self,agent,text,context=None):
   dependencies=spec.topology.get_dependencies(agent.id)
   reports={key:context['reports'][key] for key in dependencies}
   # Compose the exact handoff here; the backend receives no global context.
   for key,report in reports.items():
    excerpt=str(report)[:7000]
    text += f'\n--- {key} ---\n{excerpt}\n'
    node_event('handoff',delivery_id=f'{output_dir.name}/{key}/{agent.id}',
               from_node=key,to_node=agent.id,text=excerpt,
               payload_sha256=hashlib.sha256(excerpt.encode()).hexdigest(),
               truncated=len(str(report))>len(excerpt),adoption=None)
   context=None
   node_event('node_start',node=agent.id,model_id=agent.model_id,role=agent.role)
   if dry_run:
    content=('```python\n'+starter+'\n```') if agent.id==terminal else f'Mock report by {agent.id}'
    result=AgentResult(agent_id=agent.id,content=content,success=True)
   else:
    duty = agent.prompt
    if agent.id==terminal:
     duty += (' Deliver the entire file in a Python fence or use research_write_candidate. '
              'Check the candidate with the public preflight.')
    else:
     duty += ' Send a concrete report to the downstream nodes. Reference observable evidence.'
    task_prompt = duty+'\n'+text
    result=self.delegate.run(agent,task_prompt,context)
   (output_dir/f'agent_{agent.id}.json').write_text(json.dumps({
    'content':result.content,'success':result.success,'error':result.error,
    'metadata':result.metadata},ensure_ascii=False,default=str))
   node_event('node_end',node=agent.id,success=result.success,report=f'agent_{agent.id}.json')
   if not result.success:failures.append({'agent':agent.id,'error':result.error})
   return result
 old=runtime_mod._get_runner_class
 runtime_mod._get_runner_class=lambda backend:RoleRunner if backend=='smolagents' else old(backend)
 try:final,metadata=runtime_mod.MasRuntime(spec).run(prompt)
 finally:runtime_mod._get_runner_class=old
 (output_dir/'aggregator_response.txt').write_text(final)
 if failures:
  (output_dir/'agent_failures.json').write_text(json.dumps(failures,ensure_ascii=False,indent=2))
 if (failures or any(not (output_dir/f'agent_{aid}.json').exists() for aid in spec.agents)):
  raise RuntimeError(f'Incomplete DAG execution: {str(failures)[:700]}')
 if any(x['agent']==terminal for x in failures):
  raise RuntimeError(f'Terminal agent failed: {str(failures)[:700]}')
 try:source=extract(final,task);origin='terminal_report'
 except ValueError:
  # Accept only terminal's own file after an audited successful write.
  audit=output_dir/'tool_audit.jsonl'
  rows=[json.loads(x) for x in audit.read_text().splitlines()] if audit.is_file() else []
  if not any(x.get('agent')==terminal and x.get('tool')=='research_write_candidate'
             and x.get('success') for x in rows):raise
  source=extract((workspace/terminal/'candidate.py').read_text(),task)
  origin='terminal_writer'
 target=output_dir/'candidate_solver.py'
 target.write_text(source,encoding='utf8')
 result={'metadata':metadata,'candidate_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
         'source':origin,'terminal':terminal,
         'agent_failures':failures,
         'configured_tools':{k:list(v.tools) for k,v in spec.agents.items()}}
 (output_dir/'mas_summary.json').write_text(json.dumps(result,indent=2,default=str))
 return result
