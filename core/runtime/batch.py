"""Supervise a single public-search worker and its assessment containers."""
import os
import subprocess
import signal
import sys
import tomllib

from core.paths import ROOT
from core.runtime.layout import task_log
from core.search.protocol import sha, write_json
from core.experience.observation import read

def display(slot, message):
    print(f"[{slot}] {message}",flush=True)


def run_worker(folder,task,task_root,replicate,image,profile,split,extra=()):
    from core.runtime.results import sync_results

    if (folder/'run.json').is_file():
        status=read(folder/'run.json')['status']
        if status in ('completed','partial'):
            return status
        raise RuntimeError(f'Interrupted run needs review: {folder}')
    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError(f'Interrupted run needs review: {folder}')
    log=task_log(folder.parent,task)
    log.parent.mkdir(parents=True,exist_ok=True)
    total=tomllib.loads((task_root/'task.toml').read_text())['agent']['timeout_sec']
    seconds=total
    command=['timeout','-k','5s',f'{seconds:g}s',sys.executable,'-Bu',
             '-m','core.search.worker','--replicate',str(replicate),'--output',str(folder),
             '--task',task,'--image',image,'--profile',profile,'--split',split,*map(str,extra)]
    docker_label=sha(str(folder.resolve()).encode())[:24]
    env=dict(os.environ,MA_RSI_DOCKER_LABEL=docker_label)
    display(str(folder.relative_to(ROOT)),f'worker starting, log={log.relative_to(ROOT)}')
    with log.open('ab',buffering=0) as stream, subprocess.Popen(
            command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            start_new_session=True) as worker:
        try:
            for line in worker.stdout:
                stream.write(line)
                display(str(folder.relative_to(ROOT)),line.decode('utf-8',errors='replace').rstrip('\r\n'))
            exit_code=worker.wait()
        except KeyboardInterrupt:
            if worker.poll() is None:
                os.killpg(worker.pid,signal.SIGTERM)
                try:
                    worker.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid,signal.SIGKILL)
                    worker.wait()
            exit_code=130
    display(str(folder.relative_to(ROOT)),f'worker exit={exit_code}')
    summary=folder/'run.json'
    if exit_code in (124,130,137) and summary.is_file():
        info=read(summary)
        if info['status']=='running':
            try:
                docker=subprocess.run(['docker','ps','-aq','--filter','label=ma-rsi-run='+docker_label],
                                      capture_output=True,text=True,timeout=10)
                if containers := docker.stdout.split():
                    subprocess.run(['docker','rm','-f',*containers],capture_output=True,timeout=15)
            except (OSError,subprocess.TimeoutExpired) as exc:
                display(str(folder.relative_to(ROOT)),f'container cleanup unavailable: {exc}')
            info.update(status='partial',stop_reason='operator_interrupted' if exit_code==130 else 'official_deadline_or_kill')
            write_json(summary,info)
            from core.evaluation.selection import save_partial_best
            save_partial_best(folder,info.get('versions',[]),info['stop_reason'])
            sync_results(folder)
    if summary.is_file():
        status=read(summary)['status']
        if status in ('completed','partial') and exit_code in (0,1,124,130,137):
            return status
    raise RuntimeError(f'Worker {folder.name} exited {exit_code}. Inspect {log}')
