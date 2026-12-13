"""Bounded, evidence-linked memory that remains inside one run."""
from core.experience.observation import read
from core.search.protocol import write_json


def update_summary(run, row, observation, proposal, assessment=None):
    path = run/'run_memory.json'
    memory = read(path) if path.is_file() else dict(attempts=0, counts={}, patterns={}, recent=[])
    advance(memory,row,observation,proposal,assessment)
    write_json(path,memory)


def advance(memory,row,observation,proposal,assessment):
    outcome = 'accepted' if row['counted'] else 'duplicate' if row['valid'] else 'failed'
    memory['attempts'] += 1
    memory['counts'][outcome] = memory['counts'].get(outcome, 0) + 1
    diagnosis = observation.get('diagnosis') or {}
    entry = dict(attempt=row['label'], action=proposal['prediction']['action'] if proposal else 'initial',
                 outcome=outcome, score=row.get('metric'), delta=observation.get('score_delta'),
                 generation_s=round(row['generation_elapsed_s'], 1),
                 public_check_s=row.get('selfcheck_elapsed_s'), fault=observation.get('fault'),
                 evidence=observation['evidence_refs'][:5], diagnosis=diagnosis,
                 node_requests=observation.get('node_effort'),
                 citation_status=observation.get('status'),adoption=observation.get('adoption'))
    if not row['valid']:
        memory['last_failure']=dict(attempt=row['label'],stage=row.get('failed_stage'),
                                    error=str(row.get('error',''))[:320],diagnosis=diagnosis,
                                    next_check=str(observation.get('next_check') or '')[:180])
    memory['recent'] = (memory['recent'] + [entry])[-5:]
    if outcome == 'accepted' and (not memory.get('best') or entry['score'] > memory['best']['score']):
        memory['best'] = entry
    for pattern in observation.get('signals', []):
        kind = pattern['kind']
        counts = memory['patterns'].setdefault(kind, dict(count=0, last=None, previous=None))
        counts.update(count=counts['count']+1, previous=counts['last'],
                      last={'attempt':row['label'], 'node':pattern.get('node'), 'evidence':pattern['evidence']})
    if proposal:
        assessment = assessment or {}
        exp = proposal.get('experiment') or {}
        pred = proposal['prediction']
        trial = dict(attempt=row['label'], parent=proposal['parent'], action=pred['action'],
                     mechanism=exp.get('mechanism','')[:240], measure=exp.get('measure','')[:120],
                     mas_reason=pred.get('rationale','')[:150], alternative=pred.get('alternative'),
                     evidence=pred.get('evidence_id'),expected=pred.get('score_direction'),
                     falsifier=exp.get('falsifier','')[:120],
                     change_excerpt=str((observation.get('anchors') or {}).get('code_text',''))[:160],
                     implementation=assessment.get('implementation'), outcome=assessment.get('research_outcome'),
                     delta=assessment.get('score_delta'), process_test=pred.get('local_test'),
                     process_met=assessment.get('local_prediction_met'),
                     next_check=str(observation.get('next_check') or exp.get('check',''))[:160])
        if exp.get('strategy'):
            trial['strategy']=exp['strategy']
            trial['rejected_route']=exp.get('rejected_route','')[:140]
        if assessment.get('attribution'):
            # Keep earlier histories byte-replayable. New plans are never labelled as facts.
            trial['planned_mechanism']=trial.pop('mechanism')
            trial['attribution']=assessment['attribution']
        memory['trials']=(memory.get('trials',[])+[trial])[-8:]
        if trial['outcome'] in ('up','down','invalid'):
            contrast=dict(attempt=trial['attempt'],delta=trial['delta'])
            if 'planned_mechanism' in trial:
                info=trial['implementation'] or {}
                contrast.update(scope=info.get('scope'),observed_edits=info.get('edit_sample'),attribution=trial['attribution'])
            else:
                contrast=dict(attempt=trial['attempt'],mechanism=trial['mechanism'],delta=trial['delta'])
            memory.setdefault('contrasts',{})[trial['outcome']]=contrast



def replay(run, count):
    """Rebuild the exact bounded input before an attempt, including paired controls."""
    from core.experience.observation import rows
    events=rows(run/'events.jsonl')
    memory=dict(attempts=0,counts={},patterns={},recent=[])
    by_kind={}
    for e in events:
        if e.get('label'):
            by_kind.setdefault(e['event'],{}).setdefault(e['label'],e)
    for label,row in list(by_kind.get('attempt_finished',{}).items())[:count]:
        advance(memory,row,by_kind['local_observation'][label],
                by_kind.get('proposed',{}).get(label),by_kind.get('prediction_assessed',{}).get(label))
    if memory['attempts']!=count:
        raise ValueError('Missing history records')
    return bounded(memory)



def bounded(memory, limit=12000):
    """Remove whole records, never slice serialized JSON or modify the ledger."""
    from copy import deepcopy
    import json
    value=deepcopy(memory)
    for field in ('recent','trials','patterns','contrasts','best'):
        while len(json.dumps(value,ensure_ascii=False))>limit and value.get(field):
            items=value[field]
            if isinstance(items,list):
                items.pop(0)
            elif field=='best':
                del value[field]
            else:
                del items[next(iter(items))]
    return value


def compact_messages(messages, limit):
    """Keep instructions, task and newest complete exchanges. Use a soft character budget."""
    if not limit or sum(len(m['content']) for m in messages)<=limit:
        return messages
    first_user=next((i for i,m in enumerate(messages) if m['role']=='user'),None)
    if first_user is None or first_user+4>=len(messages):
        return messages
    pinned=set(range(first_user+1)) | set(range(len(messages)-3,len(messages)))
    pinned.update(i for i,m in enumerate(messages) if m['role']=='system')
    remaining=limit-2200-sum(len(messages[i]['content']) for i in pinned)
    for i in reversed(range(first_user+1,len(messages)-3)):
        if i in pinned:
            continue
        remaining-=len(messages[i]['content'])
        if remaining<0:
            break
        pinned.add(i)
    removed=[m for i,m in enumerate(messages) if i not in pinned]
    if not removed:
        return messages
    notes=['Earlier exchanges compacted. Excerpts are incomplete observations. Re-read current candidate.py '
           'and history summary before relying on old source or claims.']
    for m in removed[-7:]:
        notes.append(m['role']+' excerpt: '+m['content'][-230:])
    result=messages[:first_user+1]+[dict(role='user',content='\n'.join(notes))]
    result.extend(m for i,m in enumerate(messages) if i>first_user and i in pinned)
    return result if sum(len(m['content']) for m in result)<sum(len(m['content']) for m in messages) else messages
