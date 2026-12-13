"""Compile declarative, model-proposed DAG edits."""
from copy import deepcopy
import re

import yaml

from core.runtime.generation import TOOLS, validate_yaml
from core.runtime.providers import model_pool
from core.search.identity import config_identity

MODES = {
    'rewire': 'Change report edges. Node removal is allowed as part of rewiring. Add no nodes.',
    'expand': 'Add one or more nodes and adjust dependencies. Remove no nodes.',
    'shrink': 'Remove one or more nodes. Reconnect surviving nodes as needed. Add no nodes.',
}
EDIT_FIELDS = ('add_nodes', 'remove_nodes', 'add_edges', 'remove_edges')
NODE_ID = re.compile(r'[A-Za-z0-9_-]{1,64}')


def terminal_id(config):
    graph = config['topology']['reports_to']
    terminal, = (node for node in config['agents'] if not graph.get(node))
    return terminal


def parse_edges(entries):
    result = []
    for edge in entries:
        if (not isinstance(edge,list) or len(edge)!=2
                or any(not isinstance(node,str) or not NODE_ID.fullmatch(node) for node in edge)):
            raise ValueError('Each edge needs two valid node IDs')
        result.append(tuple(edge))
    if len(result)!=len(set(result)):
        raise ValueError('Duplicate edge edit')
    return result


def compile_edit(parent, mode, edit):
    """Retain incumbent bindings and validate the complete resulting executable graph."""
    if mode not in MODES:
        raise ValueError('Choose one registered topology mode')
    if not isinstance(edit,dict):
        raise ValueError('Custom topology requires an edit object')
    if 'mode' in edit:
        if edit['mode']!=mode:
            raise ValueError('Topology mode does not match the selected action')
        edit = {key:value for key,value in edit.items() if key!='mode'}
    unknown = set(edit)-set(EDIT_FIELDS)
    if unknown:
        raise ValueError('Unknown topology edit fields: '+', '.join(sorted(unknown))[:160])
    if any(not isinstance(edit.get(field,[]),list) for field in EDIT_FIELDS):
        raise ValueError('Topology edit fields must be arrays')
    new_nodes = edit.get('add_nodes',[])
    removed = edit.get('remove_nodes',[])
    if mode=='expand':
        if not new_nodes or removed:
            raise ValueError('Expansion needs added nodes and allows no node removal')
    elif new_nodes or (mode=='shrink' and not removed):
        raise ValueError('This topology mode requires no new nodes and shrink requires a removal')

    child = deepcopy(parent)
    agents = child['agents']
    graph = child['topology']['reports_to']
    baseline = parent['agents'][terminal_id(parent)]

    if (any(not isinstance(node,str) or node not in agents for node in removed)
            or len(removed)!=len(set(removed))):
        raise ValueError('Remove existing nodes once each')
    terminal = terminal_id(parent)
    if terminal in removed:
        raise ValueError('Cannot remove the registered solver writer')
    original_nodes = set(agents)
    for spec in new_nodes:
        if (not isinstance(spec,dict) or set(spec)!={'id','role','prompt','model_id','evidence_id','model_reason'}
                or not all(isinstance(value,str) and value.strip() for value in spec.values())):
            raise ValueError('Each new node needs id, role, prompt, model_id, evidence_id and model_reason')
        if spec['model_id'] not in model_pool() or len(spec['model_reason'].strip())<12:
            raise ValueError('Choose an active qualified model and explain its suitability for this node')
        node = spec['id']
        if not NODE_ID.fullmatch(node) or node in original_nodes or node in agents:
            raise ValueError('Added node ID must be valid and new')
        budgets = {key:baseline[key] for key in ('temperature','max_tokens') if key in baseline}
        agents[node] = dict(id=node,role=spec['role'].strip(),prompt=spec['prompt'].strip(),
                            agent_type='CodeAgent',model_id=spec['model_id'],tools=sorted(TOOLS),**budgets)

    removed_edges = parse_edges(edit.get('remove_edges',[]))
    added_edges = parse_edges(edit.get('add_edges',[]))
    if mode=='rewire' and not any(
            source not in removed and target not in removed
            for source,target in (*removed_edges,*added_edges)):
        raise ValueError('Rewiring must change an edge between surviving nodes. Choose shrink for removal alone.')
    if set(removed_edges)&set(added_edges):
        raise ValueError('The same edge cannot be both added and removed')
    for source,target in removed_edges:
        if target not in graph.get(source,[]):
            raise ValueError(f'Cannot remove absent edge {source} -> {target}')
        graph[source].remove(target)
    for node in removed:
        del agents[node]
        graph.pop(node,None)
    for source,targets in graph.items():
        graph[source] = [target for target in targets if target not in removed]
    for source,target in added_edges:
        if source not in agents or target not in agents:
            raise ValueError(f'Edge references missing node {source} -> {target}')
        targets = graph.setdefault(source,[])
        if target in targets:
            raise ValueError(f'Edge already exists {source} -> {target}')
        targets.append(target)
    child['topology']['reports_to'] = {source:targets for source,targets in graph.items() if targets}
    _, candidate_terminal = validate_yaml(yaml.safe_dump(child))
    if candidate_terminal != terminal:
        raise ValueError('Topology must preserve the registered solver writer')
    if config_identity(parent)==config_identity(child):
        raise ValueError('Topology edit makes no executable change')
    return child
