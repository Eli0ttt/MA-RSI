"""Compile legal changes, rank the configuration pool and check registered predictions."""
from copy import deepcopy
import json
import math
import re
from statistics import median

import yaml

from core.experience.observation import changes, evidence, read, rows
from core.search.identity import config_identity
from core.search.experiments import decision_object, RESEARCH_PROMPT, research_packet, parse_research, implementation
from core.search.protocol import DECISION_PROMPT, append, read_protocol
from core.runtime.providers import meta_model, seed_model, selector_fallback_model
from core.search.topology import MODES, compile_edit
from core.runtime.requests import complete, remaining_time, retryable_error
from core.evaluation.selection import measurements
from core.runtime.generation import validate_yaml

LOCAL_TESTS = {
    'target_modified': 'A valid distinct solver changes the registered AST scope. This alone cannot verify behavior.',
    'no_step_limit': 'All configured nodes finish successfully without exhausting their steps.',
    'writer_probed_final': 'Writer ran a passing runtime probe on the exact delivered bytes.',
    'all_handoffs_full': 'All configured edges deliver their payload without truncation',
}
REVIEW_PROMPTS = {
    'evidence_reviewer': 'Compare upstream claims about an earlier solver with its actual source. Locate one discrepancy and give an executable check.',
    'feasibility_reviewer': 'Identify the earliest infeasible step. Name its exact precondition and give the downstream node a reproducible check.',
}


PROMPT_EDITS = {
    'evidence': 'Support one actionable decision with an explicit evidence identifier and a public check that could disprove it.',
    'contract': 'Check the required interface and cost budget first. Deliver the smallest complete result that satisfies both.',
}


def compile_options(config, models):
    for node, agent in config['agents'].items():
        for model in models:
            if agent['model_id'] != model:
                child = deepcopy(config)
                child['agents'][node]['model_id'] = model
                yield f'model/{node}/{model}', 'model', child
        if not any(agent['prompt'].endswith(edit) for edit in PROMPT_EDITS.values()):
            for key, edit in PROMPT_EDITS.items():
                child = deepcopy(config)
                child['agents'][node]['prompt'] = agent['prompt'].strip()+'\n\n'+edit
                yield f'prompt/{node}/{key}', 'prompt', child


def verified_diff(before, after, kind, topology_edit=None, topology_mode=None):
    diff = changes(before,after)
    fields = [row['field'] for row in diff]
    allowed = False
    if kind in ('regenerate','keep'):
        allowed = not fields
    elif kind in ('model','prompt'):
        attribute = {'model':'model_id','prompt':'prompt'}[kind]
        allowed = set(before['agents'])==set(after['agents']) and bool(fields) and all(
            row['field'] in {f'agents.{node}.{attribute}' for node in before['agents']}
            and isinstance(row['after'],str) and bool(row['after'].strip()) for row in diff)
    elif kind == 'topology':
        allowed = after==compile_edit(before,topology_mode,topology_edit)
    if not allowed:
        raise ValueError(f'Compiled diff violates {kind}')
    return diff


def config_pool(run, events):
    attempts, configs, sources = {}, {}, {}
    for event in events:
        if event['event']!='attempt_finished':
            continue
        result, config, _ = evidence(run,event['label'])
        if any(event.get(key)!=value for key,value in result.items()):
            raise ValueError('Attempt ledger and receipt differ')
        key = config_identity(config)
        group = configs.setdefault(key,dict(config=config,attempts=[],valid=[]))
        group['attempts'].append(result)
        attempts[result['label']] = result
        if result['valid'] and result['counted']:
            # Identical code has one measurement series, even across configurations.
            source = sources.setdefault(result.get('solver_identity') or result['solver_sha256'],result)
            group['valid'].append((result, source))
    teams = {}
    for key,group in configs.items():
        distinct = {(r.get('solver_identity') or r['solver_sha256']):(r,base) for r,base in reversed(group['valid'])}
        if not distinct:
            continue
        scored = [(r,measurements(run,base)) for r,base in distinct.values()]
        center = median(series['score'] for _,series in scored)
        representative, _ = min(scored,key=lambda pair: (
            -pair[1]['score'],pair[1]['spread'],pair[0]['selfcheck_elapsed_s'],pair[0]['label']))
        teams[key] = dict(config=group['config'],parent=representative,median=center,
                          rate=len(group['valid'])/len(group['attempts']),
                          time=median(r.get('generation_elapsed_s',0) for r in group['attempts']),
                          attempts=[r['label'] for r in group['attempts']])
    return attempts, teams


class NoLegalChange(ValueError):
    """The registered search policy has exhausted its legal menu."""



def slot_context(config, node):
    agent = config['agents'][node]
    graph = config['topology']['reports_to']
    incoming = sorted(config['agents'][source]['role'] for source, targets in graph.items() if node in targets)
    outgoing = sorted(config['agents'][target]['role'] for target in graph.get(node, ()))
    return (agent['role'], agent['prompt'], tuple(incoming), tuple(outgoing), tuple(sorted(agent['tools'])))


def observations(run, events):
    """Retain compact receipts and slot-local facts, with raw evidence on disk."""
    facts, bindings = {}, {}
    for event in events:
        label = event.get('label')
        if event['event'] == 'attempt_finished':
            facts[label+'/receipt'] = {key:event.get(key) for key in
                ('valid','counted','failed_stage','metric','duplicate_of','generation_elapsed_s','selfcheck_elapsed_s')}
            check = event.get('selfcheck') or {}
            facts[label+'/receipt'].update({key:check[key] for key in
                ('score_anytime','score_final','per_site','total_conflicts') if key in check})
            config = yaml.safe_load((run/label/'config.yaml').read_text())
            trace = rows(run/label/'nodes.jsonl')
            starts = {item['node']:item['time_ns'] for item in trace if item['event']=='node_start'}
            referenced={r['delivery_id'] for r in trace if r['event']=='downstream_reference' and r['verified']}
            for node, spec in config['agents'].items():
                output = next((item for item in trace if item['event']=='node_output' and item['node']==node),{})
                end = next((item for item in trace if item['event']=='node_end' and item['node']==node),{})
                if node not in starts:
                    continue
                ref = f'{label}/node/{node}'
                fact = dict(kind='node_receipt', slot=node, role=spec['role'], model=spec['model_id'],
                            success=end.get('success'), requests=output.get('requests'),
                            reports=[dict(to=r['to_node'],truncated=r['truncated'],cited=r['delivery_id'] in referenced)
                                     for r in trace if r['event']=='handoff' and r['from_node']==node],
                            step_limit=any(t['event']=='node_step_limit' and t['node']==node for t in trace),
                            elapsed_s=round((end['time_ns']-starts[node])/1e9,1) if 'time_ns' in end else None,
                            public_score=event.get('metric'), evidence_file=f'{label}/nodes.jsonl')
                facts[ref] = fact
                bindings.setdefault(slot_context(config,node),{}).setdefault(spec['model_id'],[]).append((ref,fact))
        elif event['event'] == 'local_observation':
            facts[event['observation_id']] = dict(diagnosis=event.get('diagnosis'), adoption=event.get('adoption'),
                citation_status=event.get('status'),
                delta=event.get('score_delta'), local_change=event.get('local_change'),
                signals=event.get('signals',[])[:5], delivery_facts=event.get('delivery_facts',[])[:5])
    return facts, bindings


def model_cards(team, bindings, models, margin, explore=False):
    """Offer matched evidence or explicitly untested options for a struggling slot."""
    config, label = team['config'], team['parent']['label']
    candidates = {}
    durations=[fact['elapsed_s'] for items in bindings.values() for group in items.values()
               for _,fact in group if fact.get('elapsed_s') is not None]
    typical=median(durations) if durations else None
    for node, spec in config['agents'].items():
        matching = bindings.get(slot_context(config,node),{})
        current = matching.get(spec['model_id'], [])
        evidence = next((ref for ref,_ in current if ref==f'{label}/node/{node}'), None)
        if evidence is None:
            continue
        def summarize(items):
            scores = [fact['public_score'] for _,fact in items if fact['public_score'] is not None]
            timings = [fact['elapsed_s'] for _,fact in items if fact['elapsed_s'] is not None]
            return dict(n=len(items), failures=sum(fact['success'] is False for _,fact in items),
                        score=median(scores) if scores else None, elapsed_s=median(timings) if timings else None)
        origin = summarize(current)
        established = [model for model in models if model!=spec['model_id'] and model in matching]
        supported = []
        for model in established:
            result = summarize(matching[model])
            gains = (result['score'] is not None and origin['score'] is not None
                     and result['score'] > origin['score']+margin)
            latency = (result['elapsed_s'] is not None and origin['elapsed_s'] is not None
                       and result['elapsed_s'] < .75*origin['elapsed_s'] and not result['failures']
                       and result['score'] is not None and origin['score'] is not None
                       and result['score'] >= origin['score']-margin)
            if gains or latency:
                supported.append((model,result))
        # Cold starts are eligible during a trial or after observed friction.
        pressure=any(fact['success'] is False or fact.get('step_limit') for _,fact in current)
        slow=bool(typical and sum((f.get('elapsed_s') or 0)>2*typical for _,f in current)>=2)
        if explore or (not supported and (pressure or slow)):
            supported.extend((model,summarize([])) for model in models
                             if model!=spec['model_id'] and model not in matching)
        for model,result in supported:
            refs = [evidence] + [ref for ref,_ in matching.get(model, [])[-2:]]
            refs.extend(ref for ref,fact in current if fact.get('step_limit') or fact['success'] is False
                        or (slow and (fact.get('elapsed_s') or 0)>2*typical))
            candidates[f'model/{node}/{model}'] = dict(slot=node, refs=list(dict.fromkeys(refs)),
                        current=origin,candidate=result,exploratory=result['n']==0,
                        repeated_slow_slot=slow,typical_node_seconds=typical)
    ranked = sorted(candidates, key=lambda key:(candidates[key]['exploratory'],
                        -(candidates[key]['current']['elapsed_s'] or 0),key))
    return {key:candidates[key] for key in ranked}


def selector_request(message, payload, on_call, on_rejection, *, route=None):
    messages = [dict(role='system',content=message),
                dict(role='user',content=json.dumps(payload,ensure_ascii=False,separators=(',',':')))]
    params = dict(role='selector',on_request=on_call,temperature=0,max_tokens=2400)
    primary = route or meta_model()
    try:
        return complete(primary,messages,**params)
    except Exception as error:
        if not retryable_error(error) or remaining_time()<=0:
            raise
        fallback = selector_fallback_model()
        if not fallback or fallback==primary:
            raise
        if on_rejection:
            on_rejection('transport_failover',type(error).__name__,None)
        print(f'selector_route_failover primary={primary} fallback={fallback}',flush=True)
        return complete(fallback,messages,**params)


REVIEW_PROMPT = DECISION_PROMPT + """
Inspect matched_comparisons before editing. A negative treatment delta weakens
support for repeating that intervention. It cannot isolate model skill when code differs.
A cited report is evidence of reference only. Lack of citation cannot establish non-use.
For missing comparisons of competing reports or duplicated work, evaluate a rewire.
Prefer a targeted prompt or dependency fix over another cold model swap when the
observed bottleneck is coordination. Do not reward novelty alone.
Review how the parent MAS would execute the proposed solver experiment. Identify a concrete
shortcoming from the DAG, delivery text, failure receipts, previous trials or a missing skill.
Choose one mutation type or retain the current MAS when keep is available.
For repeated exhaustion consider role-matched models, shorter duties or a smaller graph.
For scope drift check actual edits first: helper replacement can be legitimate. For missing
analysis request an operational prompt with a specific calculation or falsification check.
Untested models are experiments. Never infer ability from a name or a single team score.
A same-history control may be run. Use only keys present in actions. If keep is available and
chosen, name the rejected key in alternative and explain the tradeoff. Keep still runs the solver
experiment. Predict solver score versus the parent including algorithm changes, independently
of the local workflow prediction. Choose a test sensitive to the bottleneck (target_modified
for scope drift, no_step_limit for exhaustion, handoff checks for rewiring).
Return one JSON object, no markdown. Required fields:
 action: exact key from actions
 evidence_id: exact key from evidence (for model changes one of the slot's refs)
 local_test: exact key from tests, referring to the resulting graph
 expected: boolean expected test result
 score_direction: up, flat or down in the higher-is-better ledger
 rationale: concrete mechanism linked to the cited observation
 tradeoff: evidence-based comparison with the alternative.
Only add the following fields when applicable:
- To change multiple prompts or models, add edits (list of additional action keys of the
  same kind, distinct slots). For prompt/custom supply prompts mapping existing node IDs
  to complete replacements instead.
- For topology supply topology with add_nodes, remove_nodes, add_edges, remove_edges arrays.
  For every added node include exactly id, role, prompt, model_id, evidence_id, model_reason.
  Choose a model_id from expansion_models. Cite a node receipt from the chosen model if observed,
  otherwise a relevant observed node as the baseline. Explain the capability gap, latency and
  test for the new role. Never extrapolate ability from a model name. Prefer parallel branches. Edges are [source,target]. Preserve the writer
  as sole sink. Removing nodes drops incident edges. Use exactly one listed mode.
Never mix mutation kinds. Diagnose infrastructure errors separately.
"""


def review_answer(data, packet):
    if not isinstance(data,dict):
        raise ValueError('Expected one JSON object')
    action=data.get('action')
    if isinstance(action,str) and action.strip().lower()=='keep':
        action='keep'
    if not isinstance(action,str) or action not in packet['actions']:
        raise ValueError('Copy an action key exactly from actions')
    fields=('evidence_id','local_test','expected','score_direction','rationale','tradeoff')
    answer={k:data.get(k) for k in fields}
    for key in ('rationale','tradeoff'):
        if not isinstance(answer[key],str) or len(answer[key].strip())<10:
            raise ValueError('Give a concrete explanation for '+key)
        answer[key]=answer[key].strip()[:600]
    if not isinstance(answer['score_direction'],str):
        raise ValueError('Expected up, flat or down')
    answer.update(action=action,selection_source='mas_review')
    for key in ('edits','prompts','topology'):
        if data.get(key) not in (None,[],{}):
            answer[key]=data[key]
    if action!='keep':
        answer['alternative']='keep'
    else:
        alternative=data.get('alternative')
        if isinstance(alternative,str) and alternative!='keep' and alternative in packet['actions']:
            answer['alternative']=alternative
        alternatives=[key for key in packet['actions'] if key!='keep' and key in answer['tradeoff']]
        if alternatives and 'alternative' not in answer:
            answer['alternative']=max(alternatives,key=len)
    return prediction(answer,packet)


def choose(packet,on_call=None,on_rejection=None):
    payload={k:v for k,v in packet.items() if k!='legal'}
    payload['actions']=deepcopy(packet['actions'])
    for card in payload['actions'].values():
        if card.get('diff'):
            card['diff']=[dict(field=d['field'],after=str(d['after'])[-250:]) for d in card['diff']]
    for turn in range(2):
        instruction=REVIEW_PROMPT
        if packet.get('allocation',{}).get('fixed'):
            instruction+='\nFixed control: keep the parent MAS. Explain a hypothetical alternative without applying it.'
        if packet.get('allocation',{}).get('reserved'):
            instruction+=(
                '\nThis is a reserved offspring evaluation. The incumbent remains available. '
                'Choose one mutation kind from the listed actions. Use the solver '
                'evidence to identify a bottleneck and a concrete responsibility change. '
                'For untested models specify the uncertainty and target role. Never infer skill '
                'from a name. Avoid repeating the previous intervention without new evidence. '
                'For prompt/custom give a complete operational prompt, not a citation reminder.')
        response=selector_request(instruction,payload,on_call,on_rejection)
        choice=response.choices[0] if response.choices else None
        content=(choice.message.content or '') if choice else ''
        try:
            data=decision_object(content)
            return review_answer(data,packet)
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            detail=str(exc)[:240]
            if on_rejection:
                on_rejection('mas_review',f'{detail} chars={len(content)}',getattr(choice,'finish_reason',None))
            if turn:
                raise ValueError('Invalid MAS review: '+detail) from exc
            payload['repair']=dict(error=detail,previous_reply=content[:1800],
                                   request='Correct this response using the same experiment and exact keys.')


def prediction(answer, packet):
    action=answer.get('action')
    if (not isinstance(action,str) or not isinstance(answer.get('evidence_id'),str)
            or action not in packet['actions'] or answer['evidence_id'] not in packet['evidence']):
        raise ValueError('Unknown action/evidence ID')
    if (not isinstance(answer.get('local_test'),str) or answer['local_test'] not in packet['tests']
            or type(answer.get('expected')) is not bool):
        raise ValueError('Invalid local prediction')
    directions = ('up','down','flat')
    if answer.get('score_direction') not in directions or not str(answer.get('rationale','')).strip():
        raise ValueError('Missing direction or rationale')
    card = packet['actions'][action]
    kind = card['kind']
    edits = answer.get('edits',[])
    if not isinstance(edits,list) or (edits and (kind not in ('prompt','model') or action=='prompt/custom')):
        raise ValueError('Grouped edits must use exactly one prompt or model kind')
    if 'prompts' in answer or action=='prompt/custom':
        prompts = answer.get('prompts')
        if action!='prompt/custom' or not isinstance(prompts,dict) or not prompts or not all(
                node in card['nodes'] and isinstance(value,str) and value.strip() and len(value)<=4000
                for node,value in prompts.items()):
            raise ValueError('Custom prompt replacements require existing nodes and bounded nonempty text')
    if kind=='topology':
        edit=answer.get('topology')
        compile_edit(yaml.safe_load(packet['parent_mas_yaml']),card['topology_mode'],edit)
        for node in edit.get('add_nodes',[]):
            observed=packet['expansion_models'].get(node['model_id'])
            ref=node['evidence_id']
            if observed is None or packet['evidence'].get(ref,{}).get('kind')!='node_receipt':
                raise ValueError('Use an exact expansion_models key and a real node receipt as evidence_id')
            if observed and ref not in observed:
                raise ValueError('Select evidence_id from the chosen model receipts in expansion_models')

    elif 'topology' in answer:
        raise ValueError('Topology edits cannot be combined with another mutation')
    comparison = card.get('model_comparison')
    if comparison and answer['evidence_id'] not in comparison['refs']:
        raise ValueError('Model change requires evidence from its selected slot')
    nodes = set()
    for key in [action,*edits]:
        other = packet['actions'].get(key) if isinstance(key,str) else None
        if (not other or other['kind']!=kind or other['parent']!=card['parent']
                or (edits and (len(other['diff'])!=1 or
                     other['diff'][0]['field'].split('.')[1] in nodes))):
            raise ValueError('Grouped edits need distinct nodes, the same parent and one mutation kind')
        if edits:
            nodes.add(other['diff'][0]['field'].split('.')[1])
            support = other.get('model_comparison')
            if kind=='model' and (not support or not all(ref in packet['evidence'] for ref in support['refs'])):
                raise ValueError('Every changed model slot requires registered evidence')
    return {**answer, 'falsifier':dict(test=answer['local_test'],value=not answer['expected'])}


def review_pressure(events, attempts, identity, facts):
    """Only count recent observations of this MAS. No benchmark or model preferences."""
    labels=[k for k,v in attempts.items() if v['config_identity']==identity][-4:]
    issues={}
    def note(key,label):
        issues.setdefault(key,[]).append(label)
    for item in events:
        label=item.get('label')
        if label not in labels or item['event']!='prediction_assessed':
            continue
        scope=item['implementation']['scope']
        if scope in ('target_missing','target_unchanged'):
            note('check_scope',label)
        if item['research_outcome'] in ('invalid','duplicate'):
            note('delivery',label)
        if item['research_outcome'] in ('down','duplicate','invalid'):
            target=item['implementation'].get('target')
            if target:
                note('unsuccessful/'+str(attempts[label].get('parent'))+'/'+target,label)
    for key,fact in facts.items():
        label=key.split('/')[0]
        if label in labels and fact.get('step_limit'):
            note('step_limit/'+fact['slot'],label)
            note('team_exhaustion',label)
    return {k:sorted(set(v)) for k,v in issues.items() if len(set(v))>=2}


def allocation(attempts, protocol, pressure):
    """Reserve opportunities to test configurations. Never promote them by decree."""
    history=list(attempts.values())
    slots=protocol['effective_version_limit']
    left=slots-sum(r['counted'] for r in history)
    # A failed treatment still spent the opportunity. Controls are not new decisions.
    trials=[r for r in history if r['operator']=='mutation']
    cap=min(protocol.get('exploration_trials',0),max(0,slots-3))
    due=False
    fixed=protocol.get('mas_policy')=='fixed'
    if not fixed and len(trials)<cap and left>=2:
        due=(not trials or bool(pressure) or left<=cap-len(trials)+1
             or (left<=slots//2 and history[-1]['operator'] in ('keep','regeneration')))
    return dict(fixed=fixed,reserved=due,completed=len(trials),target=cap,versions_left=left,
                previous_edits=[r.get('mutation_kind') or r['operator'] for r in trials])


def plan(run, selector=None, *, audit=False, researcher=None):
    def count():
        if not audit:
            append(run/'events.jsonl',event='meta_request',role='selector',requests=1)
    def rejected(stage,detail,finish):
        if not audit:
            append(run/'events.jsonl',event='selector_response_rejected',stage=stage,detail=detail,finish_reason=finish)
    if selector is None:
        def selector(packet):
            return choose(packet,count,rejected)
    events=rows(run/'events.jsonl')
    protocol=read_protocol(run)
    attempts,teams=config_pool(run,events)
    if not teams:
        raise ValueError('No valid configuration')
    pool=protocol['models']
    options, cards = {}, {}
    seen={config_identity(yaml.safe_load((run/e['label']/'config.yaml').read_text()))
          for e in events if e['event']=='attempt_finished'}
    facts,bindings=observations(run,events)
    def add(name,kind,team,child,model_comparison=None):
        if config_identity(child) in seen:
            return
        try:
            validate_yaml(yaml.safe_dump(child),set(pool)|{seed_model()})
            diff=verified_diff(team['config'],child,kind)
        except ValueError:
            return
        options[name]=(team,child)
        cards[name]=dict(kind=kind,parent=team['parent']['label'],diff=diff,
                         model_comparison=model_comparison)
    from core.experience.transfer import selected_skills
    memory_path=run/'run_memory.json'
    from core.experience.rolling import bounded
    memory=bounded(read(memory_path)) if memory_path.is_file() else {}
    skills=selected_skills(run,protocol)
    agenda=research_packet(run,attempts,memory,skills)
    from core.runtime.requests import budget_snapshot
    agenda['shared_output_budget']=budget_snapshot()
    agenda['remaining_seconds']=int(remaining_time()) if math.isfinite(remaining_time()) else None
    agenda['versions_left']=protocol['effective_version_limit']-sum(r['counted'] for r in attempts.values())
    agenda['previous_rejection']=next((e.get('detail') for e in reversed(events)
                                      if e['event'] in ('rejected','proposed')),None)
    pending=next((e for e in reversed(events) if e['event'] in ('research_planned','attempt_started')),None)
    reuse=not audit and pending and pending['event']=='research_planned'
    for turn in range(2):
        if reuse:
            label,experiment=pending['parent'],pending['experiment']
            break
        if researcher is None:
            instruction=RESEARCH_PROMPT
            if turn:
                instruction+='\nReturn only one JSON object, no analysis, tags or markdown. Escape string newlines.'
            route=None
            if turn and agenda['repair'].get('format_error'):
                route=selector_fallback_model() or protocol.get('partner_model')
                if route and route!=meta_model() and not audit:
                    append(run/'events.jsonl',event='research_format_retry',model=route)
            reply=selector_request(instruction,agenda,count,rejected,route=route)
            content=(reply.choices[0].message.content or '') if reply.choices else ''
        else:
            content=researcher(agenda)
        try:
            label,experiment=parse_research(content,agenda,len(attempts))
            break
        except ValueError as exc:
            finish=getattr(reply.choices[0],'finish_reason',None) if researcher is None and reply.choices else None
            rejected('research',f'{str(exc)[:180]} chars={len(content)}',finish)
            if turn:
                raise
            try:
                decision_object(content)
            except ValueError:
                agenda['repair']=dict(format_error=True,error=str(exc)[:200],
                    instruction='Regenerate from public evidence. Return all nine fields in a single object.')
            else:
                agenda['repair']=dict(error=str(exc)[:200],previous_reply=content[:1800],
                    instruction='Fix the rejected field. For repeats choose another mechanism or parent.')
    if not audit and not reuse:
        append(run/'events.jsonl',event='research_planned',parent=label,experiment=experiment,
               candidates=list(agenda['parents']))
    parent=dict(teams[attempts[label]['config_identity']],parent=attempts[label])
    pressure=review_pressure(events,attempts,attempts[label]['config_identity'],facts)
    schedule=allocation(attempts,protocol,pressure)
    # One malformed edit must not trap an entire run at the same research decision.
    if agenda.get('previous_rejection'):
        schedule.update(reserved=False,recovering=True)
    comparisons=model_cards(parent,bindings,pool,protocol['tie_band'],schedule['reserved'])
    for name,kind,child in compile_options(parent['config'],pool):
        if kind=='model' and name not in comparisons:
            continue
        add(name,kind,parent,child,model_comparison=comparisons.get(name))
    options['prompt/custom']=(parent,parent['config'])
    cards['prompt/custom']=dict(kind='prompt',parent=label,diff=[],nodes=sorted(parent['config']['agents']))
    parent_mas_yaml = (run/label/'config.yaml').read_text()
    for mode,description in MODES.items():
        if mode!='expand' and len(parent['config']['agents'])<2:
            continue
        action=f'topology/{mode}'
        cards[action]=dict(kind='topology',parent=label,
                           topology_mode=mode,description=description)
        options[action]=(parent,parent['config'])
    options['keep']=(parent,parent['config'])
    cards['keep']=dict(kind='keep',parent=label,diff=[])

    retained={ref for card in cards.values() for ref in (card.get('model_comparison') or {}).get('refs',[])}
    # Keep at least one real reference for each tested model even after its run ages out.
    latest={}
    for ref,fact in facts.items():
        if fact.get('kind')=='node_receipt':
            latest[fact['model']]=ref
    retained.update(latest.values())
    recent=set(list(attempts)[-4:])
    best=max((row for row in attempts.values() if row['valid']),key=lambda row:row['metric'],default=None)
    if best:
        recent.add(best['label'])
    recent.update(card['parent'] for card in cards.values())
    facts={key:value for key,value in facts.items() if key in retained or key.split('/')[0] in recent}
    tests=dict(LOCAL_TESTS)
    from core.evaluation.contract import PROBES
    if protocol['task'] not in PROBES:
        tests.pop('writer_probed_final')
    for source,targets in parent['config']['topology']['reports_to'].items():
        for target in targets:
            tests[f'handoff_full/{source}/{target}']='The actual handoff was delivered in full'
    prompt=dict(selected_parent=label,parent_score=measurements(run,attempts[label])['score'],
                remaining_seconds=agenda['remaining_seconds'],task=protocol['task'],attempt_count=len(attempts),legal=list(cards), actions=cards, evidence=facts,tests=tests,
                memory=memory,transferable_experience=skills,experiment=experiment,parent_mas_yaml=parent_mas_yaml,
                recent_rejections=[str(e['detail'])[:200] for e in events if e['event']=='rejected'][-2:])
    prompt['recent_handoffs'] = [
        dict(id=item['delivery_id'], source=item['from_node'], target=item['to_node'],
             truncated=item['truncated'], excerpt=item['text'][:300])
        for key in dict.fromkeys((label,next(reversed(attempts))))
        for item in [e for e in rows(run/key/'nodes.jsonl') if e['event']=='handoff'][:6]]
    prompt.update(shared_output_budget=budget_snapshot(),allocation=schedule,repeated_issues=pressure,versions_left=agenda['versions_left'],
                  matched_comparisons=[{k:v for k,v in i.items() if k in
                      ('control','treatment','score_delta','conclusion','generation_cost_delta_s','comparison_reason')}
                      for i in events if i['event']=='matched_regeneration'][-1:],
                  score_tolerance=protocol['tie_band'])
    prompt['expansion_models']={m:[ref for ref,f in facts.items()
        if f.get('kind')=='node_receipt' and f.get('model')==m] for m in pool}
    prompt['parent_levels']=validate_yaml(parent_mas_yaml,set(pool)|{seed_model()})[0].get_execution_levels()
    prompt['solver_evidence']=agenda['parents'][label]
    prompt['attempts_without_new_best']=agenda['attempts_without_new_best']
    prompt['recent_solver_results']=agenda['recent_results']
    prompt['configuration_outcomes']=[
        dict(representative=v['parent']['label'],median=v['median'],valid_rate=v['rate'],
             generation_seconds=v['time'],attempts=v['attempts']) for v in teams.values()]
    if schedule['fixed']:
        prompt.update(actions={'keep':cards['keep']},legal=['keep'])
    if schedule['reserved']:
        # The incumbent survives in the archive. Here the decision is which child to test.
        trial={k:v for k,v in cards.items() if k!='keep' and
               (v['kind']!='prompt' or k=='prompt/custom')}
        prompt.update(actions=trial,legal=list(trial))
    try:
        answer=prediction(selector(prompt),prompt)
    except (ValueError,KeyError,TypeError) as exc:
        if not schedule['reserved']:
            raise
        # Account for a failed review explicitly, preserving the solver experiment.
        rejected('exploration',str(exc)[:200],None)
        schedule.update(reserved=False,recovering=True)
        prompt.update(actions=cards,legal=list(cards))
        answer=prediction(selector(prompt),prompt)
    action=answer['action']
    cards[action]['experiment']=experiment
    if not audit:
        append(run/'events.jsonl',event='mas_review',parent=label,decision=answer,legal=prompt['legal'],allocation=schedule,repeated_issues=pressure,
               cited_fact=facts[answer['evidence_id']])
    team,child=options[action]
    card=cards[action]
    if answer.get('edits') or action=='prompt/custom':
        child=deepcopy(team['config'])
        edits=answer.get('prompts',{})
        if action!='prompt/custom':
            for key in [action,*answer['edits']]:
                change=cards[key]['diff'][0]
                _,node,field=change['field'].split('.')
                child['agents'][node][field]=change['after']
            card['slot_comparisons']=[cards[key]['model_comparison'] for key in [action,*answer['edits']]
                                      if cards[key].get('model_comparison')]
        else:
            for node,prompt_text in edits.items():
                child['agents'][node]['prompt']=prompt_text.strip()
        if config_identity(child) in seen:
            raise ValueError('Grouped mutation repeats an attempted MAS')
        card['diff']=verified_diff(team['config'],child,card['kind'])
    if card['kind']=='topology':
        edit=answer['topology']
        mode=cards[action]['topology_mode']
        child=compile_edit(team['config'],mode,edit)
        if config_identity(child) in seen:
            raise ValueError('Topology edit repeats an attempted MAS')
        cards[action]['diff']=verified_diff(team['config'],child,'topology',edit,mode)
        cards[action]['depth_before']=len(prompt['parent_levels'])
        cards[action]['depth_after']=len(validate_yaml(yaml.safe_dump(child))[0].get_execution_levels())
        cards[action]['untested_nodes']=[n['id'] for n in edit.get('add_nodes',[])
                                        if not prompt['expansion_models'][n['model_id']]]
    if answer['local_test'].startswith('handoff_full/'):
        _,src,dst=answer['local_test'].split('/')
        if dst not in child['topology']['reports_to'].get(src,[]):
            raise ValueError('Test a handoff present in the proposed graph')
    return dict(**cards[action],allocation=schedule,review_pressure=pressure,team=team['parent']['team'],candidate=child,
                parent_score=measurements(run,team['parent'])['score'],prediction=answer)


def assess(folder,parent,proposal,row,band,comparison=None):
    pred=proposal['prediction']
    trace=rows(folder/'nodes.jsonl')
    full={(e['from_node'],e['to_node']) for e in trace if e['event']=='handoff' and not e['truncated']}
    info=implementation(folder,parent,proposal,row)
    test=pred['local_test']
    if test=='all_handoffs_full':
        graph=yaml.safe_load((folder/'config.yaml').read_text())['topology']['reports_to']
        observed=full=={(source,target) for source,targets in graph.items() for target in targets}
    elif test.startswith('handoff_full/'):
        observed=tuple(test.split('/')[1:]) in full
    else:
        expected_nodes=set(yaml.safe_load((folder/'config.yaml').read_text())['agents'])
        completed={e['node'] for e in trace if e['event']=='node_end' and e['success']}
        observed={'target_modified':info['scope'] in ('target_changed','multiple_scopes'),
                  'writer_probed_final':info.get('final_probe') is True and info.get('probe_type')=='contract',
                  'no_step_limit':expected_nodes==completed and not any(e['event']=='node_step_limit' for e in trace)}[test]
    delta=row['metric']-proposal['parent_score'] if row['counted'] else None
    if comparison is not None:
        delta=comparison['delta']
    direction=None if delta is None else ('flat' if abs(delta)<=band else 'up' if delta>0 else 'down')
    experiment_comparison = None
    if proposal.get('experiment') and row['counted']:
        original = read(folder.parent/parent/'result.json')
        base, candidate = original['selfcheck'],row['selfcheck']
        experiment_comparison = {
            metric:dict(parent=base[metric],child=candidate[metric])
            for metric in ('score','score_anytime','score_final','total_conflicts','per_site')
            if metric in base and metric in candidate}
        experiment_comparison['public_selfcheck_elapsed_s'] = dict(
            parent=original['selfcheck_elapsed_s'],child=row['selfcheck_elapsed_s'])
    outcome = ('invalid' if not row['valid'] else 'duplicate' if not row['counted'] else direction or 'uncertain')
    return dict(attribution='unverified',implementation=info,research_outcome=outcome,experiment_comparison=experiment_comparison,local_observed=observed,
                local_prediction_met=observed==pred['expected'],
                score_delta=delta,comparison=comparison, score_prediction_met=None if direction is None or pred['score_direction']=='unknown'
                else direction==pred['score_direction'])
