"""Research-only, task-scoped tools. Never imported by a submitted solver."""
from __future__ import annotations
import hashlib
import json
import os
import re
import subprocess
import threading
import uuid
from pathlib import Path
from smolagents import Tool

CATALOG = {
 'research_read_context': 'Read instruction.md, the public starter.py or your private candidate.py.',
 'research_find': 'Find a literal string in one permitted file with line numbers.',
 'research_edit_candidate': 'Commit an exact, unique replacement in your own candidate.py.',
 'research_diff': 'Compare your candidate.py with the registered parent or initial starter.',
 'research_read_public': 'Start with item=summary and use only the case keys that summary advertises.',
 'research_read_feedback': 'Read the previous candidate public score and error from this run.',
 'research_read_trace': 'List available completed node traces from this run.',
 'research_read_history': 'Read this run’s rolling summary, index, or indexed artifacts by label.',
 'research_write_candidate': 'Write complete source to your own candidate.py.',
 'research_preflight': 'Check your own source against the task entrypoint and import allow-list.',
 'research_probe_candidate': 'Probe your own source with a bounded public-image contract check.'}
CATALOG_TEXT = 'Task generation tools available to each agent:\n' + '\n'.join(
 f'- {k}: {v}' for k,v in CATALOG.items())
LOCK=threading.Lock()
PUBLIC_PROBES={}
PROBE_LIMIT=4

def describe_access(task, agent_id, terminal, history):
 public='summary only'
 if task in ('bbo','inventory','graph'):
  public='summary, then an exact case/<ID> advertised in case_keys'
 elif task=='iv':
  public='summary, then practice/<ID> for an advertised practice device'
 indexed={row['label']:sorted(row['artifacts']) for row in history}
 empty=not indexed
 access = {
  'phase':'empty_history' if empty else 'completed_attempts_available',
  'scope':f'{agent_id}: read public task scope and your own current draft. Only the terminal writer delivers the official candidate.',
  'forbidden':'No arbitrary paths, other current drafts, future attempts, other runs, hidden data or graders.',
  'tools':{
   'research_read_context':{'effect':'Read public instruction or your own current draft','item':['instruction.md','starter.py','candidate.py']+(['gc_lib.py'] if task=='graph' else [])},
   'research_find':{'item':'one file listed under research_read_context','query':'literal text'},
   'research_diff':{'item':'candidate.py','effect':'bounded changes from the starting draft'},
   'research_edit_candidate':{'old':'unique exact text','new':'replacement text','effect':'commit a local edit'},
   'research_read_public':{'effect':'Read bounded public task data','item':public},
   'research_read_history':{'effect':'Read completed attempts from this run only','item':'index' if empty else 'summary, index, label, or label/key/offset; start at offset 0 and copy next_item literally. Delivery IDs are inline citations only. Source access is restricted to indexed parents and latest failure',
                            'indexed_keys':indexed,'empty':empty},
   'research_read_feedback':{'effect':'Read latest completed attempt feedback; empty at startup','item':'summary'},
   'research_read_trace':{'effect':'Find latest completed attempt node trace; empty at startup','item':'checkpoints'},
   'research_write_candidate':{'effect':'Write complete Python source to your own candidate.py only',
                               'submission_writer':agent_id==terminal,'argument':'source'},
   'research_preflight':{'effect':'Check syntax, entrypoint and imports of your private draft. The terminal must commit it first.','item':'candidate.py'},
   'research_probe_candidate':{'effect':'Bounded public-image check of your draft. The terminal must commit it first. BBO and Inventory run public optimizer cases. Graph checks coloring shape, CXR runs public validation and 2048 checks legal timed moves. Other tasks may only parse.','item':'candidate.py',
                               'shared_attempt_limit':PROBE_LIMIT,'terminal_reserve':1,
                               'after_limit':'Use preflight or complete your role'},
  },
 }
 if agent_id!=terminal:
  access['tools'].pop('research_probe_candidate')
 return access


def audit(root,agent,tool,ok,**detail):
 with LOCK:
  with (root/'tool_audit.jsonl').open('a',encoding='utf8') as f:
   f.write(json.dumps({'agent':agent,'tool':tool,'success':bool(ok),**detail})+'\n')

def candidate_was_written(root, agent, digest):
 path = root/'tool_audit.jsonl'
 if not path.is_file():
  return False
 with LOCK, path.open(encoding='utf8') as stream:
  return any(event['agent']==agent and event['tool'] in ('research_write_candidate','research_edit_candidate')
             and event['success'] and event.get('candidate_sha256')==digest
             for event in map(json.loads,stream))


class Base(Tool):
 output_type='string'
 def __init__(self,root,agent,task_root,task,terminal=None):
  if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',agent):raise ValueError('unsafe agent ID')
  self.root=Path(root).resolve();self.agent=agent;self.task_root=Path(task_root).resolve();self.task=task
  self.terminal=terminal
  self.scratch=self.root/'tool_workspace'/agent
  self.scratch.mkdir(parents=True,exist_ok=True)
  super().__init__()
 def record(self,ok,**detail): audit(self.root,self.agent,self.name,ok,**detail)
 def verified_candidate(self, path):
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  if self.agent==self.terminal and not candidate_was_written(self.root,self.agent,digest):
   self.record(False,reason='uncommitted_candidate',candidate_sha256=digest)
   return None
  return digest

def public_files(tool):
 from core.evaluation.public import ENTRY
 files={'instruction.md':tool.task_root/'instruction.md',
         'starter.py':tool.task_root/'environment/methods/main'/ENTRY.get(tool.task,'solver.py'),
         'candidate.py':tool.scratch/'candidate.py'}
 if tool.task=='graph':
  files['gc_lib.py']=tool.task_root/'environment/methods/main/gc_lib.py'
 return files


class ReadContext(Base):
 name='research_read_context';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'instruction.md, starter.py, graph gc_lib.py or candidate.py, optional /offset copied from next_item'}}
 def forward(self,item:str)->str:
  match=re.fullmatch(r'(instruction[.]md|starter[.]py|gc_lib[.]py|candidate[.]py)(?:/([0-9]{1,9}))?',item)
  path=public_files(self).get(match[1] if match else '')
  ok=path is not None and path.is_file() and not path.is_symlink()
  self.record(ok,item=item[:120],reason=None if ok else 'invalid_context_item')
  if not ok:return 'Use instruction.md, starter.py or candidate.py. Use research_read_history for prior artifacts.'
  start=int(match[2] or 0)
  data=path.read_text(encoding='utf8')
  end=start+24000
  return data[start:end]+(f'\n[next_item={match[1]}/{end}]' if end<len(data) else '')

class ReadPublic(Base):
 name='research_read_public';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'summary; then only an advertised case/<ID> or practice/<ID> key'}}
 def forward(self,item:str)->str:
  if self.task=='iv':
   cases=json.loads((self.task_root/'environment/data/practice/instances.json').read_text())['instances']
   if item=='summary':
    result={'devices':[r['id'] for r in cases],'fields':list(cases[0]),'window_points':len(cases[0]['window']),
            'extreme_points':len(cases[0]['extreme']),'read_device':'practice/<device ID>'}
   else:
    result=next((r for r in cases if item=='practice/'+r['id']),None)
    if result is None:
     self.record(False);return 'DENIED: unknown practice device'
   self.record(True);return json.dumps(result,ensure_ascii=False)
  if self.task in ('bbo','inventory','graph'):
   data=json.loads((self.task_root/'environment/data/visible.json').read_text())
   cases=data['instances']
   id_key='case_id' if self.task=='inventory' else 'name'
   advertised={f"case/{row[id_key]}":row for row in cases}
   if item=='summary':
    result={'n_instances':len(cases),'fields':sorted(cases[0]) if cases else [],
            'budget':data.get('budget'),'case_keys':list(advertised)}
   elif item in advertised:
    # Return schema and bounded public parameters, not full graphs or objective internals.
    from core.evaluation.tasks import case_fields
    result=case_fields(advertised[item])
   else:
    self.record(False,item=item[:120],reason='unknown_public_key')
    return 'Use summary, then copy one exact key from case_keys.'
  elif item!='summary':
   self.record(False,item=item[:120],reason='unknown_public_key')
   return 'Use summary for this task.'
  elif self.task=='cxr':
   base=self.task_root/'environment/data'
   result={'public_grade_rows':sum(1 for _ in (base/'grade.jsonl').open()),
           'calibration_rows':sum(1 for _ in (base/'calibration.jsonl').open())}
  elif self.task=='game2048':
   result=json.loads((self.task_root/'environment/visible_seeds.json').read_text())
  elif self.task=='tdd':
   data=json.loads((self.task_root/'environment/data/visible_cases.json').read_text())
   result={'cases':[{k:r[k] for k in ('case_id','family','category','qubits')} for r in data]}
  else:
   self.record(False);return 'DENIED: unsupported public task'
  self.record(True,item=item[:120]);return json.dumps(result,ensure_ascii=False)[:10000]

class ReadHistory(Base):
 name='research_read_history';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'index, an indexed label, or label/field/offset for paginated artifact text'}}
 def forward(self,item:str)->str:
  index=self.root/'history_index.json'
  if index.is_file():
   rows=json.loads(index.read_text())
   if item=='summary':
    summary=self.root/'history_summary.json'
    self.record(summary.is_file(),item=item)
    from core.experience.rolling import bounded
    return json.dumps(bounded(json.loads(summary.read_text())),ensure_ascii=False) if summary.is_file() else 'NO_PRIOR_SUMMARY'
   if item=='index':
    self.record(True,item=item);return json.dumps(rows,ensure_ascii=False)
   parts=item.split('/')
   record=next((row for row in rows if row['label']==parts[0]),None)
   if len(parts)==1 and record:
    self.record(True,item=item);return json.dumps(record,ensure_ascii=False)
   if not rows:
    self.record(False,item=item[:120],reason='no_prior_attempt')
    return 'NO_PRIOR_VERSION: this starting team has an empty history.'
   if not record:
    self.record(False,item=item[:120],reason='unknown_attempt')
    return 'Use one of these completed labels: '+', '.join(r['label'] for r in rows)+'. Current delivery IDs are citations, not history keys.'
   artifacts=record['artifacts']
   if parts[1]=='index' and len(parts)==2:
    self.record(True,item=item)
    return json.dumps(record)
   if len(parts)==2:
    parts.append('0')
   if len(parts)==4 and parts[2]=='next_offset':
    parts.pop(2)
   if len(parts)==3 and 'agent_'+parts[1] in artifacts:
    parts[1]='agent_'+parts[1]
   if len(parts)==3 and parts[1] not in artifacts:
    matches=[key for key,value in artifacts.items() if value==parts[1]]
    if len(matches)==1:
     parts[1]=matches[0]
   if len(parts)!=3 or parts[1] not in artifacts or not re.fullmatch(r'[0-9]{1,9}',parts[2]):
    self.record(False,item=item[:120],reason='unknown_artifact_or_offset')
    return 'Use label/key/offset. Available keys: '+', '.join(sorted(artifacts))
   path=self.root.parent/record['label']/artifacts[parts[1]]
   item='/'.join(parts)
   data=path.read_text(encoding='utf8')
   start=int(parts[2]);end=min(len(data),start+6000)
   self.record(True,item=item)
   return json.dumps(dict(text=data[start:end],next_item='/'.join(parts[:2]+[str(end)]) if end<len(data) else None),ensure_ascii=False)
  self.record(False,item=item[:120],reason='missing_history_index')
  return 'NO_PRIOR_VERSION: history index missing.'


class ReadFeedback(Base):
 name='research_read_feedback';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'Exactly summary'}}
 def forward(self,item:str)->str:
  if item!='summary':
   self.record(False);return 'DENIED: choose summary'
  index=self.root/'history_index.json'
  rows=json.loads(index.read_text()) if index.is_file() else []
  self.record(True)
  if not rows:return 'NO_PRIOR_VERSION'
  last=rows[-1]
  receipt=json.loads((self.root.parent/last['label']/last['artifacts']['receipt']).read_text())
  return json.dumps({k:receipt.get(k) for k in ('label','parent','metric','valid','error','selfcheck_elapsed_s','generation_elapsed_s','operator','duplicate_of')},ensure_ascii=False)


class ReadTrace(Base):
 name='research_read_trace';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'Exactly checkpoints'}}
 def forward(self,item:str)->str:
  if item!='checkpoints':
   self.record(False);return 'DENIED: choose checkpoints'
  index=self.root/'history_index.json'
  rows=json.loads(index.read_text()) if index.is_file() else []
  self.record(True)
  return (json.dumps([dict(label=row['label'], next_read=row['label']+'/nodes/0')
                      for row in rows if 'nodes' in row['artifacts']])
          if any('nodes' in row['artifacts'] for row in rows) else 'NO_PRIOR_NODE_TRACE')


class Find(Base):
 name='research_find';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'candidate.py, starter.py, graph gc_lib.py or instruction.md'},
         'query':{'type':'string','description':'Case-sensitive literal search, up to 200 characters'}}
 def forward(self,item:str,query:str)->str:
  path=public_files(self).get(item)
  if not path or path.is_symlink() or not path.is_file() or not 1<=len(query)<=200:
   self.record(False);return 'DENIED: use a listed file and a short nonempty query'
  hits=[]
  for n,line in enumerate(path.read_text().splitlines(),1):
   pos=line.find(query)
   if pos>=0:
    hits.append(f'{n}: '+line[max(0,pos-80):pos+240])
    if len(hits)==20:break
  self.record(True,item=item,hits=len(hits))
  return '\n'.join(hits) or 'NO_MATCH'


class DraftDiff(Base):
 name='research_diff';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'Exactly candidate.py'}}
 def forward(self,item:str)->str:
  from difflib import unified_diff
  files=public_files(self)
  current=files['candidate.py']
  source=files['starter.py']
  experiment=self.root/'experiment.json'
  if experiment.is_file():
   label=json.loads(experiment.read_text()).get('parent')
   index=json.loads((self.root/'history_index.json').read_text())
   if not (isinstance(label,str) and re.fullmatch(r'attempt_\d+',label)
           and any(r['label']==label and r.get('valid') and r['artifacts'].get('source')=='candidate_solver.py' for r in index)):
    self.record(False);return 'DENIED: unverified parent'
   source=self.root.parent/label/'candidate_solver.py'
  if item!='candidate.py' or any(p.is_symlink() or not p.is_file() for p in (source,current)):
   self.record(False);return 'DENIED: expected a regular candidate.py and verified baseline'
  data=''.join(unified_diff(source.read_text().splitlines(True),current.read_text().splitlines(True),
                           fromfile='baseline',tofile='candidate.py',n=2))
  self.record(True,changed=bool(data),truncated=len(data)>6000)
  return (data[:6000]+('\n[truncated]' if len(data)>6000 else '')) or 'NO_CHANGES'


class WriteCandidate(Base):
 name='research_write_candidate';description=CATALOG[name]
 inputs={'source':{'type':'string','description':'Complete candidate.py Python source, up to 100000 characters'}}
 def forward(self,source:str)->str:
  if not isinstance(source,str) or not source.strip() or len(source)>100000:
   self.record(False);return 'DENIED: source is empty or too long'
  path=self.scratch/'candidate.py'
  if path.is_symlink():self.record(False);return 'DENIED: symbolic link'
  fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|getattr(os,'O_NOFOLLOW',0),0o600)
  with os.fdopen(fd,'w',encoding='utf8') as f:f.write(source)
  self.record(True,candidate_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
  return 'WROTE: your candidate.py'

class EditCandidate(Base):
 name='research_edit_candidate';description=CATALOG[name]
 inputs={'old':{'type':'string','description':'Exact unique text from your candidate.py'},
         'new':{'type':'string','description':'Replacement source fragment, empty for deletion'}}
 def forward(self,old:str,new:str)->str:
  path=self.scratch/'candidate.py'
  if not path.is_file() or path.is_symlink() or not old or old==new:
   self.record(False);return 'DENIED: read the file and supply a nonempty distinct edit'
  source=path.read_text()
  if source.find(old)<0 or source.find(old)!=source.rfind(old):
   self.record(False);return 'NOT_UNIQUE: read the current file and include surrounding context'
  return WriteCandidate.forward(self,source.replace(old,new,1))


class Preflight(Base):
 name='research_preflight';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'Exactly candidate.py after writing it'}}
 def forward(self,item:str)->str:
  path=self.scratch/'candidate.py'
  if item!='candidate.py' or path.is_symlink() or not path.is_file():
   self.record(False);return 'DENIED: write your candidate.py first'
  digest = self.verified_candidate(path)
  if not digest:
   return 'DENIED: commit the complete current candidate with research_edit_candidate or research_write_candidate before preflight'
  try:
   from core.evaluation.public import static_gate
   static_gate(self.task,path.read_text(encoding='utf8'))
   self.record(True,candidate_sha256=digest);return 'PASS: syntax, task entrypoint and allowed imports; official runtime selfcheck still required'
  except Exception as exc:
   self.record(False);return f'FAIL: {type(exc).__name__}: {exc}'

class ProbeCandidate(Base):
 name='research_probe_candidate';description=CATALOG[name]
 inputs={'item':{'type':'string','description':'Exactly candidate.py, after writing it'}}
 def forward(self,item:str)->str:
  path=self.scratch/'candidate.py'
  if item!='candidate.py' or path.is_symlink() or not path.is_file():
   self.record(False);return 'DENIED: write your own candidate.py first'
  digest = self.verified_candidate(path)
  if not digest:
   return 'DENIED: commit the complete current candidate with research_edit_candidate or research_write_candidate before probing'
  reserved = self.terminal is not None and self.agent!=self.terminal
  limit = PROBE_LIMIT - int(reserved)
  with LOCK:
   used=PUBLIC_PROBES.get(str(self.root),0)
   if used<limit:PUBLIC_PROBES[str(self.root)]=used+1
  if used>=limit:
   self.record(False,reason='shared_probe_limit')
   return 'Probe quota reached for this role. Use preflight and finish.'
  from core.evaluation.public import static_gate
  try:static_gate(self.task,path.read_text(encoding='utf8'))
  except Exception as exc:
   self.record(False);return f'FAIL: {type(exc).__name__}: {exc}'
  source=path.read_text(encoding='utf8')
  from core.evaluation.contract import PROBES, probe
  if self.task in PROBES:
   result=probe(self.task,path,os.environ['MA_RSI_PUBLIC_IMAGE'],35)
   self.record(result['status']=='passed', candidate_sha256=digest,
               contract=result)
   return result['status'].upper()+': '+result['detail']
  cmd=['docker','run','--rm','-i','--network','none','--read-only',
       '--security-opt','no-new-privileges','--tmpfs','/tmp:rw,nosuid,size=256m',
       '--cpus','2','--memory','4g','--pids-limit','128',
       '-e','PYTHONDONTWRITEBYTECODE=1',os.environ['MA_RSI_PUBLIC_IMAGE'],
       'python3' if self.task=='iv' else 'python','-c','import ast,sys; ast.parse(sys.stdin.read()); print("PASS: public-image parse")']
  container='ma-rsi-probe-'+uuid.uuid4().hex
  cmd[2:2]=['--name',container]
  if label := os.environ.get('MA_RSI_DOCKER_LABEL'):
   cmd[2:2] = ['--label','ma-rsi-run='+label]
  try:
   result=subprocess.run(cmd,input=source,text=True,capture_output=True,timeout=35)
   self.record(result.returncode==0,candidate_sha256=digest,probe_type='parse_only')
   return ('PUBLIC_IMAGE_EXIT='+str(result.returncode)+'\n'+result.stdout+result.stderr)[-1200:]
  except subprocess.TimeoutExpired:
   try:
    subprocess.run(['docker','rm','-f',container],capture_output=True,timeout=8)
   except (OSError,subprocess.TimeoutExpired):
    pass
   self.record(False,reason='public_probe_timeout')
   return 'PUBLIC_PROBE_TIMEOUT after 35s. Reduce compute per public case before the full check.'
  except OSError as exc:
   self.record(False);return f'PUBLIC_IMAGE_ERROR: {type(exc).__name__}: {exc}'


FACTORIES={x.name:x for x in (ReadContext,ReadPublic,ReadFeedback,ReadTrace,ReadHistory,Find,DraftDiff,EditCandidate,WriteCandidate,Preflight,ProbeCandidate)}
def make_tool(name,root,agent,task_root,task,terminal=None):
 return FACTORIES[name](root,agent,task_root,task,terminal)
