"""Serial practice-device evaluation via the pinned task's one-device entry point."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

BUDGET, GRACE_END, HARD_STOP = 180, 195, 210
ERROR_CAP = 6.0


def timing(seconds):
    if seconds>GRACE_END:
        return 'over_grace'
    return 'grace' if seconds>BUDGET else 'within_budget'


def one_device(app, solver, record, work, hard_stop=HARD_STOP):
    truth=record['truth_logI']
    (work/'record.json').write_text(json.dumps({k:v for k,v in record.items() if k!='truth_logI'}))
    out=work/'out.json'
    start=time.monotonic()
    proc=subprocess.Popen([sys.executable,str(app/'run_solver.py'),'--solver-dir',str(solver),
                           '--record',str(work/'record.json'),'--out',str(out)],
                          cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,start_new_session=True)
    timed_out=False
    try:
        proc.wait(timeout=max(0,hard_stop-(time.monotonic()-start)))
    except subprocess.TimeoutExpired:
        timed_out=True
    finally:
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass
        proc.wait()
    seconds=time.monotonic()-start
    status='ok'
    error=ERROR_CAP
    if timed_out: status='timeout'
    elif timing(seconds)=='over_grace': status='over_grace'
    elif proc.returncode: status='solver_exit'
    else:
        try:
            pred=json.loads(out.read_text())['pred']
            if not isinstance(pred,list) or len(pred)!=len(truth) or not all(math.isfinite(v) for v in pred):
                raise ValueError('Invalid prediction vector')
            error=min(ERROR_CAP,math.fsum(abs(x-y) for x,y in zip(pred,truth))/len(truth))
        except (OSError,KeyError,TypeError,ValueError,OverflowError):
            status='invalid_prediction'
    return dict(device=record['id'],status=status,seconds=seconds,budget_status=timing(seconds),
                exit_code=proc.returncode,error=error)


def evaluate(app, solver):
    devices=json.loads((app/'data/practice/instances.json').read_text())['instances']
    if len({r['id'] for r in devices})!=24 or len(devices)!=24:
        raise ValueError('Unexpected practice lot')
    rows=[]
    for device in devices:
        with tempfile.TemporaryDirectory() as tmp:
            rows.append(one_device(app,solver,device,Path(tmp)))
    mean=math.fsum(r['error'] for r in rows)/len(rows)
    return dict(valid=all(r['status']=='ok' for r in rows),mean_practice_error=mean,
                score=-mean,devices=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--app',type=Path,default=Path('/app'))
    p.add_argument('--solver',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(evaluate(a.app.resolve(),a.solver.resolve()),allow_nan=False))
