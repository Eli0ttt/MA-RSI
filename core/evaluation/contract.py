"""Fast public-image checks for candidate contracts before the full scorer."""
import os
import subprocess
import time
import uuid

from core.evaluation.public import command

PROBES = {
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
from pathlib import Path
from tempfile import TemporaryDirectory
import selfcheck
data = json.loads((selfcheck.HERE / 'data/visible.json').read_text())
data['instances'] = [dict(name='contract', n_vertices=4, n_edges=4, target_k=3,
                          edges=[[0, 1], [1, 2], [2, 0], [2, 3]])]
with TemporaryDirectory() as workspace:
    source, output = Path(workspace)/'case.json', Path(workspace)/'result.json'
    source.write_text(json.dumps(data))
    selfcheck.run_one(str(source), str(output))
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
    cmd[python+1:] = ['-c',PROBES[task]]
    started = time.monotonic()
    try:
        result = subprocess.run(cmd,capture_output=True,text=True,timeout=seconds)
        status = ('passed' if result.returncode==0 and 'PUBLIC_CONTRACT_OK' in result.stdout
                  else 'inconclusive' if result.returncode in (125,126,127) else 'failed')
        detail = (result.stderr or result.stdout)[-1200:]
    except subprocess.TimeoutExpired:
        status,detail = 'inconclusive','Sampled check exceeded its wall-clock budget'
        try:
            subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=8)
        except (OSError,subprocess.TimeoutExpired):
            pass
    except OSError as error:
        status,detail = 'inconclusive',str(error)
    return dict(status=status,detail=detail,elapsed_s=time.monotonic()-started)
