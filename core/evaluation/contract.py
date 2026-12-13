"""Fast public-image checks for candidate contracts before the full scorer."""
import os
import subprocess
import time
import uuid

from core.evaluation.public import command, CXR_CHECK

PROBES = {
    'cxr': """
import contextlib
import io
with contextlib.redirect_stdout(io.StringIO()):
    exec(%r)
print('PUBLIC_CONTRACT_OK')
""" % CXR_CHECK,
    'bbo': """
import selfcheck
solver = selfcheck._load_optimizer(selfcheck.DEFAULT_SOLVER)
cases = selfcheck.DATA['instances']
for index in (0, len(cases)-1):
    case = cases[index]
    selfcheck._run_one(solver, case, seed=selfcheck._run_seed(case, instance_index=index, seed_index=0),
                       budget=int(selfcheck.DATA['budget']))
print('PUBLIC_CONTRACT_OK')
""",
    'inventory': """
import json
import selfcheck
data = json.loads((selfcheck.ROOT/'data/visible.json').read_text())
selfcheck.run(data['instances'][0], 0x9E3779B1, int(data['budget']))
print('PUBLIC_CONTRACT_OK')
""",
    'graph': """
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import selfcheck
sys.path.insert(0, str(selfcheck.HERE / 'methods' / 'main'))
import gc_lib
reference_tabucol = gc_lib.reference_tabucol
invalid_durations = []

def checked_tabucol(n, adj, k, seed, seconds, max_iters=10**9):
    if not isinstance(seconds, (int,float)) or not math.isfinite(seconds) or not 0 <= seconds <= 45:
        invalid_durations.append(seconds)
        raise ValueError('reference_tabucol requires a relative duration of at most 45 seconds')
    return reference_tabucol(n, adj, k, seed, min(float(seconds), 0.1), max_iters=max_iters)

gc_lib.reference_tabucol = checked_tabucol
data = json.loads((selfcheck.HERE / 'data/visible.json').read_text())
data['instances'] = [dict(name='contract', n_vertices=4, n_edges=4, target_k=2,
                          edges=[[0, 1], [1, 2], [2, 3], [3, 0]])]
with TemporaryDirectory() as workspace:
    source, output = Path(workspace)/'case.json', Path(workspace)/'result.json'
    source.write_text(json.dumps(data))
    selfcheck.run_one(str(source), str(output))
    if invalid_durations:
        raise ValueError('reference_tabucol received an invalid relative duration')
    ok, _, detail = selfcheck.check_coloring(data['instances'][0], json.loads(output.read_text())['colors'])
    if not ok:
        raise ValueError(detail)
print('PUBLIC_CONTRACT_OK')
""",
    'game2048': """
import signal
from pathlib import Path
from evaluate import load_policy
from game2048 import legal_moves

def timed_out(*_):
    raise TimeoutError('2048 policy exceeded the public per-move limit')

signal.signal(signal.SIGALRM, timed_out)
policy = load_policy(Path('/app/methods/main/policy.py'))
boards = (
    ((0, 0, 0, 2), (0, 0, 0, 0), (0, 0, 0, 0), (0, 2, 0, 0)),
    ((128, 64, 32, 16), (8, 4, 2, 2), (16, 8, 4, 2), (32, 16, 8, 0)),
)
# Cover asymmetric boundaries where only a subset of directions is legal.
boards += tuple(tuple(tuple(2 if (r,c)==corner else 0 for c in range(4))
                      for r in range(4)) for corner in ((0,0),(0,3),(3,0),(3,3)))
for board in boards:
    signal.setitimer(signal.ITIMER_REAL, 5)
    try:
        move = policy.choose_move(board)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    if move not in legal_moves(board):
        raise ValueError(f'Illegal 2048 move: {move!r}')
print('PUBLIC_CONTRACT_OK')
""",
}


def probe(task, source, image, seconds):
    name = 'ma-rsi-contract-' + uuid.uuid4().hex
    cmd = command(task,source,image)
    cmd[2:2] = ['--name',name,'--security-opt','no-new-privileges']
    if label := os.environ.get('MA_RSI_DOCKER_LABEL'):
        cmd[2:2] = ['--label','ma-rsi-run='+label]
    python = cmd.index('python')
    cmd[python+1:] = ['-c',sampled_script(task,source,PROBES[task])]
    started = time.monotonic()
    try:
        result = subprocess.run(cmd,capture_output=True,text=True,timeout=seconds)
        status = ('passed' if result.returncode==0 and 'PUBLIC_CONTRACT_OK' in result.stdout
                  else 'inconclusive' if result.returncode in (125,126,127) else 'failed')
        detail = (result.stderr + result.stdout if result.returncode==0 else result.stderr or result.stdout)[-1200:]
    except subprocess.TimeoutExpired:
        status,detail = 'inconclusive','Sampled check exceeded its wall-clock budget'
        try:
            subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=8)
        except (OSError,subprocess.TimeoutExpired):
            pass
    except OSError as error:
        status,detail = 'inconclusive',str(error)
    return dict(status=status,detail=detail,elapsed_s=time.monotonic()-started)


def sampled_script(task, source, script):
    """Observe line reach only in the existing isolated sample, never in scoring."""
    import difflib
    import ast
    import json
    import re
    folder=source.parent
    if folder.parent.name=='tool_workspace':
        folder=folder.parent.parent
    experiment=folder/'experiment.json'
    if not experiment.is_file():
        return script
    parent=json.loads(experiment.read_text()).get('parent','')
    if not re.fullmatch(r'attempt_\d+',parent):
        return script
    old=folder.parent/parent/'candidate_solver.py'
    if not old.is_file():
        return script
    before=old.read_text().splitlines()
    after=source.read_text().splitlines()
    try:
        tree=ast.parse('\n'.join(after))
    except SyntaxError:
        return script
    statements={n.lineno for n in ast.walk(tree) if isinstance(n,ast.stmt)
                and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant))}
    lines=[i+1 for tag,_,_,start,end in difflib.SequenceMatcher(None,before,after).get_opcodes()
           if tag in ('replace','insert') for i in range(start,end)
           if i+1 in statements][:256]
    if not lines:
        return script
    from core.evaluation.public import ENTRY
    task_path='/app/methods/main/'+ENTRY.get(task,'solver.py')
    return trace_script(script,task_path,lines)


def trace_script(script, filename, lines):
    return f"""
import sys
_ma_lines=set({lines!r})
_ma_left=20000
_ma_hits=set()
def _ma_trace(frame, event, arg):
    global _ma_left
    if frame.f_code.co_filename != {filename!r}:
        return None
    _ma_left-=1
    if _ma_left<=0:
        sys.settrace(None)
        return None
    if event=='line':
        if frame.f_lineno in _ma_lines:
            _ma_hits.add(frame.f_lineno)
        if _ma_hits==_ma_lines:
            sys.settrace(None)
            return None
    return _ma_trace
sys.settrace(_ma_trace)
""" + script + """
sys.settrace(None)
if _ma_left==20000:
    print('SAMPLE_NO_TARGET_FRAME')
else:
    print('SAMPLED_CHANGED_LINES',len(_ma_hits),len(_ma_lines),'hits',sorted(_ma_hits)[:24], 'capped', _ma_left<=0)
"""
