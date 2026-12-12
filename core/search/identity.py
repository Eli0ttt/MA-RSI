"""Operational identities for deduplication. Raw digests still verify artifacts."""
import ast
import sys

from core.search.protocol import canonical


def solver_identity(source, *, legacy=False):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        # Python 3.12 added type_params to functions and classes.
        if not legacy and getattr(node,'type_params',None)==[]:
            del node.type_params
        for field, value in ast.iter_fields(node):
            if isinstance(value, list) and field in ('body','orelse','finalbody'):
                value[:] = [child for child in value if not isinstance(child, ast.Pass)
                            and not (isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant))]
    options = {'show_empty':True} if not legacy and sys.version_info>=(3,13) else {}
    return canonical(ast.dump(tree, include_attributes=False, **options))


def config_identity(config):
    agents = {}
    for name, spec in config['agents'].items():
        agents[name] = {key: value for key, value in spec.items() if key != 'id'}
        agents[name]['tools'] = sorted(spec['tools'])
    edges = {source: sorted(targets)
             for source, targets in config['topology']['reports_to'].items() if targets}
    return canonical(dict(backend=config.get('backend'), agents=agents, reports_to=edges,
                          execution=config.get('execution')))
