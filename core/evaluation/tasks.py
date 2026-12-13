"""Task registry shared by the search worker and batch entry points."""
from core.evaluation.bbo import TASK as BBO_TASK, evaluate_bbo
from core.evaluation.inventory import TASK as INVENTORY_TASK, evaluate_inventory
from core.evaluation.public import (
    CXR_TASK, GAME2048_TASK, GRAPH_TASK, IV_TASK, TDD_TASK,
    evaluate_cxr, evaluate_game2048, evaluate_graph, evaluate_iv, evaluate_tdd,
)

TRAIN_TASKS = {'bbo': BBO_TASK, 'inventory': INVENTORY_TASK, 'graph': GRAPH_TASK,
               'game2048': GAME2048_TASK, 'cxr': CXR_TASK}
TEST_TASKS = {'iv': IV_TASK, 'tdd': TDD_TASK}
EVALUATORS = {'bbo': evaluate_bbo, 'inventory': evaluate_inventory,
              'graph': evaluate_graph, 'cxr': evaluate_cxr, 'game2048': evaluate_game2048,
              'iv': evaluate_iv, 'tdd': evaluate_tdd}


def case_fields(row):
    names={'name','case_id','dim','kind','budget','lower','upper','variable_types','regime',
           'periods','replications','n_vertices','n_edges','target_k'}
    return {key:value for key,value in row.items() if key in names}
