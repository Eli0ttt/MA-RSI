"""Parse the pinned BBO public selfcheck receipt."""
import json
import math

from core.evaluation.public import NAMES, ROOT, checked_output

TASK = ROOT / 'train' / NAMES['bbo']


def parse_selfcheck_output(stdout: str) -> dict:
    required = {'score','score_anytime','score_final','mean_final_latent_objective'}
    for line in stdout.splitlines():
        try: result = json.loads(line)
        except json.JSONDecodeError: continue
        if isinstance(result,dict) and required.issubset(result):return result
    raise ValueError('Official BBO selfcheck emitted no complete score')


def evaluate_bbo(source, folder, image, seconds, name=None):
    output = checked_output('bbo', TASK, source, folder, image, seconds, name=name)
    receipt = parse_selfcheck_output(output)
    if (receipt['metric'], receipt['direction'], receipt['n_instances'], receipt['n_seeds'],
        receipt['budget']) != ('oracle_normalized_auc70_final30', 'higher', 12, 20, 120):
        raise ValueError('BBO selfcheck protocol differs from the pinned task')
    if not all(math.isfinite(receipt[k]) for k in
               ('score', 'score_anytime', 'score_final', 'mean_final_latent_objective')):
        raise ValueError('Nonfinite BBO selfcheck result')
    values=receipt.get('by_case')
    if values is not None:
        cases=json.loads((TASK/'environment/data/visible.json').read_text())['instances']
        ids={case['name'] for case in cases}
        if (set(values)!=ids or any(not math.isfinite(v) or not 0<=v<=1 for v in values.values())
                or not math.isclose(math.fsum(values.values())/len(ids),receipt['score'],rel_tol=0,abs_tol=1e-12)):
            raise ValueError('BBO case scores differ from the official aggregate')
    return receipt
