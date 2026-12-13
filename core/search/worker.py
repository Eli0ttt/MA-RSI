"""Run a task search using the configured initial team."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

from core.evaluation.public import ENTRY
from core.evaluation.tasks import EVALUATORS, TEST_TASKS, TRAIN_TASKS
from core.experience.observation import evidence, record, rows
from core.paths import MANIFEST, STARTING_MAS
from core.runtime.generation import execute, require_research_backend, validate_yaml
from core.search.identity import config_identity, solver_identity
from core.experience.rolling import update_summary


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_files(folder):
    files={'source':'candidate_solver.py','receipt':'result.json','nodes':'nodes.jsonl'}
    for report in folder.glob('agent_*.json'):
        files[report.stem]=report.name
    for draft in (folder/'tool_workspace').glob('*/candidate.py'):
        files['draft_'+draft.parent.name]=draft.relative_to(folder).as_posix()
    return {key: name for key, name in files.items() if (folder / name).is_file()}


def agent_history(history, proposal):
    """Expose lineage artifacts plus one recent public result and failure."""
    lineage={proposal['parent']}
    latest_valid=next((r['label'] for r in reversed(history) if r['counted']),None)
    latest_failure=next((r['label'] for r in reversed(history) if not r['valid']),None)
    allowed=lineage | {latest_valid,latest_failure}
    selected = [dict(label=r['label'], valid=r['valid'], metric=r.get('metric'),
                 error=str(r.get('error',''))[:400] or None,
                 artifacts={k:v for k,v in r['artifacts'].items()
                            if k in ('receipt','nodes') or (k.startswith('agent_') and r['label'] in lineage)
                            or (k=='source' and r['label'] in lineage | {latest_failure})
                            or (k==f"draft_{r.get('terminal_node','writer')}" and r['label']==latest_failure)})
            for r in history if r['label'] in allowed]
    return selected


def run(out, replicate, image, backend_version, *, task, profile='smoke', split='train',
        memory_path=None, target_score=None):
    from core.search.evolution import NoLegalChange, assess, plan, verified_diff
    from core.search.protocol import PARENTS, append, make_protocol
    from core.runtime.providers import seed_document, model_pool, seed_model
    from core.evaluation.selection import decision_rechecks, finalize, measurements, save_partial_best, unresolved, regeneration_comparison
    from core.experience.transfer import load_memory, applicable_template

    groups = {'train': TRAIN_TASKS, 'test': TEST_TASKS}
    if split not in groups or task not in groups[split]:
        raise ValueError('Task does not belong to this split')
    task_root = groups[split][task]
    revision = json.loads(MANIFEST.read_text())['revision']
    memory = load_memory(memory_path, revision, task, profile) if memory_path else None
    template = applicable_template(memory, task) if memory else None
    os.environ['MA_RSI_PUBLIC_IMAGE'] = image
    protocol = make_protocol(task,task_root,profile,split,replicate,image,digest(memory_path) if memory_path else None)
    if target_score is not None and not math.isfinite(target_score):
        raise ValueError('Target public score must be finite')
    limit = protocol['effective_version_limit']
    protocol['target_score'] = target_score
    evaluate = EVALUATORS[task]
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Run directory is not empty: {out}')
    frozen = out/'input'
    frozen.mkdir()
    for team in PARENTS:
        source = STARTING_MAS/(team+'.yaml')
        rendered = yaml.safe_dump(seed_document(yaml.safe_load(source.read_text())),sort_keys=False)
        validate_yaml(rendered,{*model_pool(),seed_model()})
        (frozen/source.name).write_text(rendered)
    shutil.copyfile(task_root/'instruction.md',frozen/'instruction.md')
    parents = list(PARENTS)
    if memory is not None:
        # Only the selected template is frozen as a starting YAML. No other Train run is copied.
        save(frozen/'transfer_memory.json',dict(skills=memory['skills'],source_tasks=memory['source_tasks']))
    if template is not None:
        validate_yaml(yaml.safe_dump(template))
        name = template['name']
        (frozen/(name+'.yaml')).write_text(yaml.safe_dump(template, sort_keys=False))
        parents.append(name)
    info = dict(protocol, task=task_root.name, revision=revision, group='ma_rsi_v3',
                public_image=image, backend_version=backend_version,
                task_toml_sha256=digest(task_root/'task.toml'),
                starter_sha256=digest(task_root/'environment/methods/main'/ENTRY.get(task,'solver.py')),
                parents={name:digest(frozen/(name+'.yaml')) for name in parents})
    protocol.update(revision=revision, parents=info['parents'], task_toml_sha256=info['task_toml_sha256'],
                    starter_sha256=info['starter_sha256'])
    if memory is not None:
        protocol['frozen_memory_sha256'] = digest(frozen/'transfer_memory.json')
        info['frozen_memory_sha256'] = protocol['frozen_memory_sha256']
    ledger = out/'events.jsonl'
    ledger.touch()
    history, versions = [], []
    origins = set()
    protocol_path=out/'protocol.yaml'
    protocol_path.write_text(yaml.safe_dump(protocol,sort_keys=False))
    info['protocol_sha256']=digest(protocol_path)
    save(frozen/'run.json',info)
    from core.runtime.requests import start_meter
    meter = start_meter(protocol['output_token_limit'])
    started = time.monotonic()
    deadline = started+protocol['agent_seconds']
    os.environ['MA_RSI_WORKER_DEADLINE'] = str(deadline)

    def elapsed():
        return time.monotonic()-started

    def log(event, **fields):
        if 'label' in fields:
            fields.setdefault('attempt_id',fields['label'])
        append(ledger,event=event,elapsed_seconds=elapsed(),**fields)

    def checkpoint(status, stage, active=None, reason=None):
        w={row['config_identity'] for row in history if row['valid']}
        used={row['solver_identity']:row for row in reversed(history) if row['valid']}
        events=rows(ledger)
        request_count=sum(r.get('requests',0)+r.get('diagnostic_requests',0) for r in events)
        request_count+=sum(r.get('generation_requests',0) for r in history)
        target = next((row for row in history if target_score is not None and row['valid']
                       and row['metric']>=target_score),None)
        value=dict(output_budget=meter.snapshot(),status=status,stage=stage,active_attempt=active,replicate=replicate,calls_used=request_count,
                   stop_reason=reason,valid_versions=len(versions),target_versions=limit,
                   attempts=len(history),n_configs=len(w),elapsed_seconds=elapsed(),versions=versions,
                   mas_mutations=sum(r['operator']=='mutation' for r in history),
                   mas_keeps=sum(r['operator']=='keep' for r in history),
                   mas_controls=sum(r['operator']=='regeneration' for r in history),
                   best_visible=max((measurements(out,row)['score'] for row in used.values()),default=None),
                   hidden_score=None, first_target_attempt=target['label'] if target else None,
                   first_target_seconds=target['elapsed_to_public_result_s'] if target else None,
                   first_target_requests=target['requests_through_public_result'] if target else None)
        if task=='graph':
            value.update(visible_total_conflicts=-value['best_visible'] if value['best_visible'] is not None else None,
                         original_metric=None,normalised_score=None)
        save(out/'run.json',dict(info,**{k:v for k,v in value.items() if k not in info}))

    def compile_candidate(proposal):
        source=yaml.safe_dump(proposal['candidate'],sort_keys=False)
        previous=yaml.safe_load((out/proposal['parent']/'config.yaml').read_text())
        candidate=yaml.safe_load(source)
        actual_diff=verified_diff(previous,candidate,proposal['kind'],
                                  proposal['prediction'].get('topology'),proposal.get('topology_mode'))
        if actual_diff!=proposal['diff']:
            raise ValueError('Registered change differs from compiled YAML')
        return source, validate_yaml(source)[0]

    def attempt(team, handed, proposal=None, evaluation_kind='generation', compiled=None, summary_bytes=None):
        label = f'attempt_{len(history):03d}'
        folder = out/label
        parent = proposal['parent'] if proposal else None
        if proposal:
            config_text,spec=compiled or compile_candidate(proposal)
        else:
            config_text=(frozen/(team+'.yaml')).read_text()
            spec,_=validate_yaml(config_text)
        folder.mkdir()
        config=folder/'config.yaml'
        config.write_text(config_text)
        if proposal and proposal.get('experiment'):
            save(folder/'experiment.json',dict(proposal['experiment'],parent=parent,
                 collaboration=('Follow the registered solver experiment using your configured roles.'
                                if proposal.get('pair_id') else proposal['prediction']['rationale'])))

        cfg=yaml.safe_load(config_text)
        from core.search.topology import terminal_id
        terminal=terminal_id(cfg)
        if proposal:
            log('proposed',label=label,**{k:v for k,v in proposal.items() if k!='candidate'},
                candidate_sha256=digest(config))
        filepath=folder/'history_index.json'
        save(filepath,handed)
        rolling = out/'run_memory.json'
        if handed and rolling.is_file():
            from core.experience.rolling import bounded
            snapshot=json.loads(summary_bytes) if summary_bytes is not None else json.loads(rolling.read_text())
            save(folder/'history_summary.json',bounded(snapshot))
            row_context_end=snapshot['attempts']
        else:
            row_context_end=0
        kind = proposal['kind'] if proposal else None
        operator = ('initial' if kind is None
                    else 'regeneration' if evaluation_kind=='regeneration' else 'keep' if kind=='keep' else 'mutation')
        row=dict(label=label,history_through=row_context_end,team=team,parent=parent,terminal_node=terminal,valid=False,counted=False,
                 operator=operator, mutation_kind=kind if operator=='mutation' else None,
                 topology_mode=proposal.get('topology_mode') if proposal else None,
                 experiment_id=proposal.get('experiment',{}).get('id') if proposal else None,
                 config_sha256=digest(config),config_identity=config_identity(cfg),
                 history_sha256=hashlib.sha256(filepath.read_bytes()+b'\0'+
                      ((folder/'history_summary.json').read_bytes() if (folder/'history_summary.json').is_file() else b'')).hexdigest(),
                 evaluation_kind=evaluation_kind)
        if task!='bbo':
            row['task']=task
        log('attempt_started',**row,writer_model=spec.agents[terminal].model_id,
            history=[h['label'] for h in handed],
            action=proposal['prediction']['action'] if proposal else 'initial_parent')
        checkpoint('running','search',label)
        print(f'{label} team={team} stage=generation',flush=True)
        stage='generation'
        generation_started=time.monotonic()
        source=folder/'candidate_solver.py'
        check_started=None
        generation_finished=None
        try:
            execution=execute(config,task_root,task,folder,handed)
            if execution:
                row['delivery_source']=execution.get('source')
            stage='trajectory_check'
            nodes=[json.loads(line) for line in (folder/'nodes.jsonl').read_text().splitlines()]
            ends=[n['node'] for n in nodes if n['event']=='node_end' and n['success']]
            edges=[(n['from_node'],n['to_node']) for n in nodes if n['event']=='handoff']
            expected=[(a,b) for a,targets in spec.topology.reports_to.items() for b in targets]
            if sorted(ends)!=sorted(spec.agents) or sorted(edges)!=sorted(expected):
                raise RuntimeError('Node trace does not cover the configured DAG')
            generation_finished=time.monotonic()
            stage='public_selfcheck'
            remaining=deadline-generation_finished
            if remaining<=0:
                raise TimeoutError('Official research budget exhausted')
            check_args={} if task in TEST_TASKS else {'name':out.parent.name+'-'+out.name.lower()+'-'+label}
            source_sha = digest(source)
            same_source = next((old for old in history if old['counted']
                                and old['solver_sha256']==source_sha),None) if split=='train' else None
            if same_source:
                evidence(out,same_source['label'])
                prior = out/same_source['label']/'selfcheck.stdout'
                shutil.copyfile(prior,folder/'selfcheck.stdout')
                receipt = same_source['selfcheck']
                row['public_receipt_reused_from'] = same_source['label']
            else:
                from core.evaluation.contract import PROBES, probe
                if task in PROBES:
                    stage='candidate_contract'
                    audit = rows(folder/'tool_audit.jsonl')
                    passed = next((item['contract'] for item in reversed(audit)
                                   if item['tool']=='research_probe_candidate' and item['success']
                                   and item.get('candidate_sha256')==source_sha
                                   and item.get('contract',{}).get('status')=='passed'),None)
                    contract = dict(passed,reused_tool_probe=True) if passed else probe(task,source,image,min(35,remaining))
                    save(folder/'contract.json',dict(contract,source_sha256=source_sha,image=image))
                    if contract['status']=='failed':
                        raise ValueError(contract['detail'])
                    stage='public_selfcheck'
                print(f'{label} stage=public_selfcheck',flush=True)
                checkpoint('running','public_selfcheck',label)
                check_started=time.monotonic()
                if check_started>=deadline:
                    raise TimeoutError('Official research budget exhausted')
                receipt=evaluate(source,folder,image,deadline-check_started,**check_args)
            if not math.isfinite(receipt['score']):
                raise ValueError('Nonfinite official public score')
            row.update(valid=True,metric=receipt['score'],selfcheck=receipt)
        except Exception as exc:
            row.update(failed_stage=stage,error=f'{type(exc).__name__}: {exc}')
        if task=='graph':
            row.update(visible_total_conflicts=row.get('selfcheck',{}).get('total_conflicts'),
                       original_metric=None,normalised_score=None)
            print(f"{label} Graph visible_total_conflicts={row['visible_total_conflicts']} "
                  "Original metric=pending_hidden Normalised score=pending_hidden",flush=True)
        now=time.monotonic()
        row['generation_requests']=sum(item.get('requests',0) for item in rows(folder/'nodes.jsonl')
                                       if item['event']=='node_output')
        row['elapsed_to_public_result_s'] = now-started
        row['requests_through_public_result'] = (
            row['generation_requests'] + sum(old['generation_requests'] for old in history)
            + sum(event.get('requests',0)+event.get('diagnostic_requests',0) for event in rows(ledger))
        )
        row['generation_elapsed_s']=(generation_finished or now)-generation_started
        row['selfcheck_elapsed_s']=now-check_started if check_started is not None else None
        row['solver_sha256']=digest(source) if source.is_file() else None
        if not row['valid'] and any(token in row.get('error','').lower() for token in (
                'error code: 401','error code: 403','insufficient credits')):
            row['fatal_backend']=True
        if row['valid']:
            row['solver_identity'] = solver_identity(source.read_text())
            duplicate=next((v for v in versions if v['solver_identity']==row['solver_identity']),None)
            if duplicate:
                row['duplicate_of']=duplicate['label']
            else:
                row['counted']=True
                versions.append({k:row[k] for k in ('label','team','config_sha256','solver_sha256','solver_identity','metric')})
        stdout=folder/'selfcheck.stdout'
        row['stdout_sha256']=digest(stdout) if stdout.is_file() else None
        # Keep only real, distinct drafts. Never traverse another attempt.
        workspace=folder/'tool_workspace'
        written={e['agent'] for e in rows(folder/'tool_audit.jsonl')
                 if e['tool'] in ('research_write_candidate','research_edit_candidate') and e['success']}
        for draft in workspace.glob('*/candidate.py'):
            if draft.parent.name not in written or digest(draft)==row['solver_sha256']:
                draft.unlink()
                if not any(draft.parent.iterdir()):
                    draft.parent.rmdir()
        if workspace.is_dir() and not any(workspace.iterdir()):
            workspace.rmdir()
        for path in (folder/'selfcheck.stderr',folder/'official.stderr'):
            if path.is_file() and not path.stat().st_size:
                path.unlink()
        # Experiment and bounded context are execution inputs reconstructed from the ledger.
        for name in ('experiment.json','history_summary.json'):
            (folder/name).unlink(missing_ok=True)
        save(folder/'result.json',row)
        row['artifacts']=trace_files(folder)
        log('attempt_finished',label=label,parent=parent,operator=row['operator'],valid=row['valid'],
            counted=row['counted'],metric=row.get('metric'),solver_sha256=row['solver_sha256'],
            result_sha256=digest(folder/'result.json'))
        assessment={}
        if proposal:
            comparison=None
            if protocol['timing_sensitive'] and row['counted'] and evaluation_kind=='generation':
                base=next(old for old in history if old['label']==parent)
                safety=deadline-limit*max([row['selfcheck_elapsed_s'],*checks])
                decision_rechecks(out,base,row,evaluate,safety)
                before,after=measurements(out,base),measurements(out,row)
                delta=after['score']-before['score']
                known=not unresolved(before,after,protocol)
                comparison=dict(delta=delta if known else None,parent_samples=before['samples'],
                                candidate_samples=after['samples'],unstable=not known)
            assessment=assess(folder,parent,proposal,row,protocol['tie_band'],comparison)
            log('prediction_assessed',label=label,diff_verified=True,**assessment)
        obs=record(out,label,'live')
        update_summary(out, row, obs, proposal, assessment)
        history.append(dict(row,local_observation=obs))
        checkpoint('running','search')
        print(label,team,'valid=',row['valid'],'counted=',row['counted'],
              'score=',row.get('metric'),row.get('error',''),flush=True)
        return history[-1]

    checkpoint('running','initial')
    for team in parents:
        if time.monotonic()>=deadline:
            break
        result=attempt(team,[])
        if result['valid']:
            origins.add(team)
        if result.get('fatal_backend'):
            break
    log('initial_evaluation_complete',valid_parents=sorted(origins))
    # Give a failed start one retry with its error receipt.
    if not origins and time.monotonic()<deadline and not any(row.get('fatal_backend') for row in history):
        for team in PARENTS:
            if time.monotonic()>=deadline:
                break
            result=attempt(team,agent_history(history,{'parent':None}))
            if result['valid']:
                origins.add(team)
            if result.get('fatal_backend'):
                break
    spent_pair=False
    reason = ('model_access_failed' if any(row.get('fatal_backend') for row in history)
              else 'no_valid_start' if not origins and time.monotonic()<deadline else 'deadline')
    failure_streak=0
    while origins and reason!='model_access_failed' and len(versions)<limit and time.monotonic()<deadline:
        if not meter.snapshot()['available']:
            reason='output_budget_exhausted'
            break
        checks=[r['selfcheck_elapsed_s'] for r in history if r['counted']]
        reserve=limit*max(checks,default=0)
        search_deadline=deadline-reserve
        if time.monotonic()>=search_deadline:
            reason='final_review_reserve'
            break
        if protocol['timing_sensitive']:
            seen={}
            for row in history:
                if row['counted']:
                    seen[row['label']]=row
            leaders=sorted(seen.values(),key=lambda row:-measurements(out,row)['score'])
            if len(leaders)>1:
                decision_rechecks(out,leaders[0],leaders[1],evaluate,search_deadline)
            if time.monotonic()>=search_deadline:
                reason='final_review_reserve'
                break
        decision_id=f'decision_{len(history):03d}_{failure_streak}'
        try:
            proposal=plan(out)
            compiled=compile_candidate(proposal)
        except NoLegalChange as exc:
            reason='no_legal_change'
            log('rejected',decision_id=decision_id,error_type=type(exc).__name__,detail=str(exc))
            print(f'{decision_id} stopped: {exc}',flush=True)
            break
        except Exception as exc:
            log('rejected',decision_id=decision_id,error_type=type(exc).__name__,detail=str(exc)[:400])
            print(f'{decision_id} rejected {type(exc).__name__}: {str(exc)[:400]}',flush=True)
            if getattr(exc,'status_code',None) in (401,403):
                reason='model_access_failed'
                break
            failure_streak+=1
            if failure_streak>=protocol['selector_failure_limit']:
                reason='decision_validation_failed' if isinstance(exc,(ValueError,KeyError,TypeError)) else 'selector_unavailable'
                break
            continue
        failure_streak=0
        handed=agent_history(history,proposal)
        pair=(proposal['kind'] in ('prompt','model','topology')
              and (proposal.get('allocation',{}).get('reserved') or proposal.get('review_pressure') or proposal['kind']=='model')
              and not spent_pair and len(versions)<=limit-3
              and time.monotonic()+2*(max(h['generation_elapsed_s'] for h in history)+max(checks))<search_deadline)
        if proposal.get('allocation'):
            print('MAS_DECISION',proposal['prediction']['action'],proposal['allocation'],flush=True)
        if pair:
            shared_summary=(out/'run_memory.json').read_bytes()
            pair_id=f"attempt_{len(history):03d}/matched_history"
            proposal=dict(proposal,pair_id=pair_id)
        child=attempt(proposal['team'],handed,proposal,compiled=compiled)
        if child.get('fatal_backend'):
            reason='model_access_failed'
            break
        parent=next(row for row in history if row['label']==proposal['parent'])
        if pair and time.monotonic()+child['generation_elapsed_s']+max(checks)<search_deadline:
            original=yaml.safe_load((out/parent['label']/'config.yaml').read_text())
            baseline=dict(proposal,candidate=original,kind='regenerate',diff=[],
                          topology_mode=None,model_comparison=None,
                          prediction=dict(proposal['prediction'],action='regenerate'))
            baseline.pop('slot_comparisons',None)
            for key in ('edits','topology','prompts'):
                baseline['prediction'].pop(key,None)
            a=attempt(proposal['team'],handed,baseline,'regeneration',summary_bytes=shared_summary)
            b=child
            if a.get('fatal_backend'):
                reason='model_access_failed'
                break
            if a['valid'] and b['valid'] and protocol['timing_sensitive']:
                decision_rechecks(out,a,b,evaluate,search_deadline)
            comparison=regeneration_comparison(out,a,b,protocol)
            log('matched_regeneration',pair_id=pair_id,origin=child['label'],
                control=a['label'],treatment=b['label'],history_sha256=a['history_sha256'],
                matched_history=a['history_sha256']==b['history_sha256'],
                **comparison,generation_cost_delta_s=b['generation_elapsed_s']-a['generation_elapsed_s'])
            spent_pair=True
    full=len(versions)==limit
    if not full and not meter.snapshot()['available']:
        reason='output_budget_exhausted'
    log('run_finished',status='completed' if full else 'partial',valid_versions=len(versions))
    selection=None
    if full:
        checkpoint('running','final_review')
        selection=finalize(out,evaluate,deadline)
        status='partial' if selection['status']=='partial_review' else 'completed'
        checkpoint(status,'final_review',reason=selection['status'])
    else:
        checkpoint('partial','search',reason=reason)
        save_partial_best(out,versions,reason)

    from core.runtime.results import sync_results
    sync_results(out)
    status = json.loads((out/'run.json').read_text())
    print(f"task_finished task={task} status={status['status']} "
          f"reason={status['stop_reason']} versions={len(versions)}/{limit}",flush=True)
    return bool(selection and selection['winner'])


if __name__=='__main__':
    from core.search.protocol import PROFILES

    parser=argparse.ArgumentParser()
    parser.add_argument('--replicate',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',choices=TRAIN_TASKS|TEST_TASKS,required=True)
    parser.add_argument('--image',required=True)
    parser.add_argument('--profile',choices=PROFILES,default='smoke')
    parser.add_argument('--split',choices=('train','test'),default='train')
    parser.add_argument('--memory',type=Path)
    parser.add_argument('--target-score',type=float)
    args=parser.parse_args()
    backend=require_research_backend()
    result = run(args.output, args.replicate, args.image, backend, task=args.task,
                 profile=args.profile, split=args.split, memory_path=args.memory,
                 target_score=args.target_score)
    sys.exit(0 if result else 1)
