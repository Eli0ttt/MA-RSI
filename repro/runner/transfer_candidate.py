"""Extract pending search rules from a frozen Train run. Never load a rule into a search."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from local_observation import changes, evidence, read, rows
from selection import finalize

ROOT = Path(__file__).resolve().parents[2]
TARGET = 'bbo_simopt_inventory'


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write_once(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f'Existing {path.name} differs from the current evidence')
        return
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def trials(run):
    records = {}
    configs = {}
    proposals = {}
    result = []
    for e in rows(run/'events.jsonl'):
        label = e.get('label')
        if e['event']=='proposed':
            if label in proposals or label in records or e['parent'] not in records:
                raise ValueError('Missing parent or late/duplicate proposal')
            proposals[label]=e
        elif e['event']=='attempt_finished':
            r,cfg,_ = evidence(run,label)
            records[label],configs[label] = r,cfg
            if not r['parent']:
                continue
            proposal=proposals[label]
            parent=r['parent']
            base=records[parent]
            diff=changes(configs[parent],cfg)
            if (proposal['parent']!=parent or proposal['parent_score']!=base['metric']
                    or proposal['candidate_sha256']!=r['config_sha256'] or diff!=proposal['diff']):
                raise ValueError('Proposal disagrees with executed config: '+label)
            edit=None
            if len(diff)==1:
                parts=diff[0]['field'].split('.')
                if len(parts)==3 and parts[0]=='agents' and parts[2]=='model_id':
                    edit=dict(node=parts[1],before=diff[0]['before'],after=diff[0]['after'])
            result.append(dict(label=label,parent=parent,edit=edit,valid=r['valid'],counted=r['counted'],
                delta=r['metric']-base['metric'] if r['valid'] else None,
                config_sha256=r['config_sha256'],solver_sha256=r['solver_sha256'],
                proposal_ref=label,receipt_ref=label+'/result.json'))
    return result,configs


def extract(records,configs):
    rules={}
    for i,child in enumerate(records):
        edit=child['edit']
        if not edit or not child['counted'] or child['delta']<=0:
            continue
        cfg=configs[child['parent']]
        for downstream in cfg['topology']['reports_to'].get(edit['node'],[]):
            earlier=[x for x in records[:i] if x['parent']==child['parent'] and x['edit']
                     and x['edit']['node']==downstream and x['counted']]
            if (len({x['edit']['after'] for x in earlier})<2 or any(x['delta']>0 for x in earlier)
                    or edit['after'] not in {x['edit']['after'] for x in earlier}):
                continue
            rule=dict(template=cfg['name'],trigger=dict(node=downstream,distinct_unsuccessful_model_edits=2,
                same_parent=True,positive_public_delta_seen=False,require_valid_distinct_sources=True),
                action=dict(inspect_direct_upstream=edit['node'],single_field='model_id',
                            compare_from=edit['before'],compare_to=edit['after']),
                status='pending',activation='validation_arm_only')
            key=fingerprint(rule)
            if key not in rules:
                rules[key]=dict(rule_id=key,rule=rule,occurrences=[])
            rules[key]['occurrences'].append(dict(parent=child['parent'],trigger_attempts=[x['label'] for x in earlier],
                                                 upstream_attempt=child['label']))
    return list(rules.values())


def export(run):
    selection=read(run/'public_selection.json')
    meta=read(run/'input/run.json')
    manifest=read(ROOT/'rsi_exam_tasks/public_manifest.json')
    if (meta['split']!='train' or meta['group']!='module3_search' or meta['task'] not in manifest['tasks']['train']
            or TARGET not in manifest['tasks']['train'] or meta['task']==TARGET
            or meta['revision']!=manifest['revision'] or selection['status']!='frozen'):
        raise ValueError('Expected a frozen, version-matched source Train search and a distinct Train target')
    if not finalize(run):
        raise ValueError('Public winner not frozen')
    records,configs=trials(run)
    matches=extract(records,configs)
    evidence_doc=dict(source_task=meta['task'],source_run=run.name,seed=meta['seed'],
                      selection_sha256=fingerprint(selection),winner=selection['winner']['label'],
                      trials=records,rule_evidence=[dict(rule_id=x['rule_id'],occurrences=x['occurrences']) for x in matches])
    if meta.get('formal_train'):
        # The formal exporter keeps occurrences in candidate_rules.json.
        evidence_doc.pop('rule_evidence')
        evidence_doc['score_field']={'bbo_noisy_continuous':'oracle_normalized_auc70_final30',
            'johnson1991_leighton_graph_coloring':'negative_total_conflicts',
            'finscope_dcf_valuation':'negative_valuation_mave'}[meta['task']]
    policy=dict(schema='ma-rsi-transfer-candidate-v1',status='pending' if matches else 'no_candidate',
                active_rules=[],rules=[dict(rule_id=x['rule_id'],**x['rule']) for x in matches],
                validation=dict(target_task=TARGET,seeds=[11,29],pool=meta['models'],valid_version_cap_per_arm=5,
                    fork='Share the two parents and the same two unsuccessful downstream edits. Freeze all completed history at that point.',
                    eligibility='First decision with a matching trigger and one remaining version in each arm. Otherwise untested.',
                    control='Run the ordinary selector without the candidate rule on the frozen prefix.',
                    intervention='Apply the rule once on the identical prefix. Change only the designated upstream model.',
                    budget='Charge the shared prefix to both arms; use equal remaining official time and the same retry allowance.',
                    primary='Best valid official mapped reward after five versions per arm, including the shared prefix.',
                    comparison='Intervention best minus control best, paired by seed. Both arms must reach five valid versions.',
                    support='Positive paired differences on both predeclared seeds with different actions; retain only target-specific support.',
                    contrary='A negative difference is counterevidence; a tie supplies no positive evidence.',
                    insufficient='No trigger, incomplete pair, or identical actions cannot validate a rule. Record each such seed.',
                    promotion='No automatic promotion; require independent task replication before general activation.',
                    topology_demonstration='No YAML admitted from a single source task.'))
    with (run/'events.jsonl').open() as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        write_once(run/'training_evidence.json',evidence_doc)
        write_once(run/'transfer_candidate.json',policy)
    print(json.dumps(dict(source=meta['task'],trials=len(records),candidate_rules=len(matches),
                          active_rules=0,target=TARGET,policy_sha256=fingerprint(policy))))
    print('TRANSFER_CANDIDATE_OK')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    export(parser.parse_args().run.resolve())
