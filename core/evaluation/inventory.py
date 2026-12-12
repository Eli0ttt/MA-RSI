"""Validate the official public Inventory score and suite size."""
import json
import math
from pathlib import Path
import re

from core.evaluation.public import ROOT, NAMES, checked_output

TASK = ROOT/'train'/NAMES['inventory']


def parse_receipt(output, task):
    pattern = (r'^visible raw_metric = ([\d.eE+-]+); mapped reward = ([\d.eE+-]+); '
               r'(\d+) cases x (\d+) repeats x (\d+) queries$')
    matches = re.findall(pattern, output, re.M)
    if len(matches)!=1:
        raise ValueError('Expected one official Inventory summary line')
    raw, reward, cases, repeats, budget = matches[0]
    raw, reward = float(raw),float(reward)
    if not all(math.isfinite(x) and 0<=x<=1 for x in (raw,reward)):
        raise ValueError('Invalid official Inventory score')
    data = task/'environment/data'
    public = json.loads((data/'visible.json').read_text())
    anchors = json.loads((data/'visible_anchors.json').read_text())
    if tuple(map(int,(cases,repeats,budget)))!=(len(public['instances']),anchors['n_seeds'],public['budget']):
        raise ValueError('Receipt disagrees with public cases, repetitions or query budget')
    receipt=dict(raw_metric=raw,score=reward,score_field='mapped_reward',direction='higher',
                 n_instances=int(cases),n_seeds=int(repeats),budget=int(budget))
    details=re.findall(r'^BY_CASE (.+)$',output,re.M)
    if details:
        if len(details)!=1:
            raise ValueError('Multiple Inventory case receipts')
        values=json.loads(details[0])
        ids=[case['case_id'] for case in public['instances']]
        if (len(values)!=len(ids) or len(set(ids))!=len(ids)
                or any(not math.isfinite(value) or not 0<=value<=1 for value in values)
                or not math.isclose(math.fsum(values)/len(ids),reward,rel_tol=0,abs_tol=1e-11)):
            raise ValueError('Inventory case rewards differ from the official aggregate')
        receipt['by_case']=dict(zip(ids,values))
    return receipt


def evaluate_inventory(source, work, image, seconds, name=None):
    output = checked_output('inventory', TASK, source, work, image, seconds, name=name)
    return parse_receipt(output,TASK)
