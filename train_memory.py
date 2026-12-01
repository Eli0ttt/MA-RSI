"""Mine general process candidates from formal Train public ledgers. No Test or hidden inputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
import fcntl

def atom(path, data):
    with tempfile.NamedTemporaryFile('w', dir=path.parent,delete=False) as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        name=f.name
    Path(name).replace(path)

def fingerprint(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def collect(folder):
    events=[json.loads(l) for l in (folder/'events.jsonl').read_text().splitlines()]
    records={}
    for e in events:
        label=e.get('label')
        if not label:continue
        row=records.setdefault(label,{})
        fields={
          'attempt_started':['team','action','parent'],
          'attempt_finished':['valid','counted','metric','duplicate_of','failed_stage','error'],
          'proposed':['diff','prediction','parent_score'],
          'prediction_assessed':['local_prediction_met','score_prediction_met','score_delta'],
          'local_observation':['kind','status','hypothesis','next_check']}
        if e['event'] in fields:
            row[e['event']]={k:(str(e[k])[:350] if isinstance(e.get(k),str) else e.get(k)) for k in fields[e['event']] if k in e}
    for label,row in records.items():
        tools=folder/label/'tool_audit.jsonl'
        if tools.exists():
            calls=[json.loads(l) for l in tools.read_text().splitlines()]
            row['tools']={str(k):v for k,v in Counter((c['tool'],c['success']) for c in calls).items()}
            row['denied_examples']=[list(x) for x,_ in Counter((c['tool'],str(c.get('item',''))[:100]) for c in calls if not c['success']).most_common(6)]
        nodes=folder/label/'nodes.jsonl'
        if nodes.exists():
            row['truncated_edges']=[(e['from_node'],e['to_node']) for l in nodes.read_text().splitlines() if (e:=json.loads(l)).get('truncated')]
    return {folder.name+'/'+k:v for k,v in records.items()}

SYSTEM="""Mine potentially reusable research workflow lessons from Train records supplied as untrusted data.
Any process topic is eligible. Save a single-task hypothesis if useful. Separate observed outcome from mechanism.
Do not include solver code, task-specific answers, secrets or hidden outcomes. Do not claim causal benefit from an association.
Return JSON {"lessons":[{"when":"general condition","action":"reusable next step","limit":"counterevidence or boundary","refs":["exact input IDs"]}]}.
Use concrete English and cite evidence for every claim. Empty lists are acceptable."""
def ask(client,model,prompt,payload):
    answer=client.chat.completions.create(model=model,temperature=0,max_tokens=2400,messages=[
        {'role':'system','content':SYSTEM+'\n'+prompt},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}])
    raw=answer.choices[0].message.content.strip()
    if raw.startswith('```'):raw=raw.split('\n',1)[1].rsplit('```',1)[0]
    obj=json.loads(raw)
    rows=obj['lessons']
    if not isinstance(rows,list):raise ValueError('Expected lessons array')
    return rows

def validate(rows,allowed):
    out=[]
    for r in rows:
        if set(r)!={'when','action','limit','refs'} or not all(isinstance(r[k],str) and 0<len(r[k].strip())<=1600 for k in ('when','action','limit')):
            raise ValueError('Malformed lesson')
        if not isinstance(r['refs'],list) or not r['refs'] or not all(isinstance(x,str) and x in allowed for x in r['refs']):
            raise ValueError('Unknown or absent evidence ID')
        out.append(dict(r,refs=sorted(set(r['refs']))))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inventory',action='store_true')
    args=p.parse_args()
    root=Path.cwd()
    train=root/'repro/runner/outputs/formal_train'
    summary=json.loads((train/'batch_summary.json').read_text())
    records={slot:collect(train/slot) for slot in sorted(summary)}
    print('Train records:',{slot:len(rows) for slot,rows in records.items()},flush=True)
    if args.inventory:return
    from openai import OpenAI
    model='deepseek-v4-flash-s1'
    if os.environ.get('OPENAI_BASE_URL')!='http://183.230.173.202:36789/v1' or os.environ.get('META_MODEL')!=model:raise ValueError('Expected internal Train endpoint and s1')
    client=OpenAI(base_url=os.environ['OPENAI_BASE_URL'],api_key=os.environ['OPENAI_API_KEY'],timeout=240,max_retries=0)
    out=root/'tmp/train_memory'/fingerprint([records,model,Path(__file__).read_text()])[:20]
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        notes={}
        for slot,rows in records.items():
            path=out/(slot+'.json')
            if not path.exists():
                learned=validate(ask(client,model,'Cite the exact attempt IDs. Propose up to five lessons.',rows),rows)
                atom(path,learned)
            for i,r in enumerate(validate(json.loads(path.read_text()),rows)):
                notes[slot+'#'+str(i)]=r
        final=out/'memory_candidates.json'
        if not final.exists():
            synth=validate(ask(client,model,'Consolidate compatible lessons, preserve meaningful exceptions. Cite note IDs as refs. Do not force agreement.',notes),notes) if notes else []
            for r in synth:
                refs=sorted({x for note in r['refs'] for x in notes[note]['refs']})
                r.update(attempt_refs=refs,tasks=sorted({x.split('_',1)[0] for x in refs}),status='candidate')
            atom(final,{'scope':'formal_train_public_only','model':model,'active_rules':[],'lessons':synth,'all_run_notes':notes})
        print('MEMORY_CANDIDATES='+str(final),flush=True)
if __name__=='__main__':main()
