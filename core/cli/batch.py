"""Qualify and launch independent tasks using the same numbered experiment batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

from core.cli.run import GROUPS
from core.paths import ROOT
from core.search.protocol import PROFILES


def run_task(task, common, start_options):
    command = [sys.executable,'-Bu','-m','core.cli.run']
    options = [*common,'--task',task]
    checked = subprocess.run([*command,'check',*options],cwd=ROOT)
    if checked.returncode:
        return checked.returncode
    return subprocess.run([*command,'start',*options,*start_options],cwd=ROOT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=GROUPS, default='train')
    parser.add_argument('--profile', choices=PROFILES, default='formal')
    parser.add_argument('--num', type=int, required=True)
    parser.add_argument('--memory', type=Path)
    parser.add_argument('tasks', nargs='*')
    args = parser.parse_args()
    tasks = args.tasks or list(GROUPS[args.split])
    if args.num<1 or len(tasks)!=len(set(tasks)) or any(task not in GROUPS[args.split] for task in tasks):
        parser.error('Use a positive run number and distinct tasks belonging to the split')
    common = ['--split',args.split,'--profile',args.profile,'--num',str(args.num)]
    start_options = ['--memory',str(args.memory.resolve())] if args.memory else []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = {pool.submit(run_task,task,common,start_options):task for task in tasks}
        results = {}
        for future in as_completed(futures):
            task = futures[future]
            results[task] = future.result()
            print('TASK_EXIT',task,results[task],flush=True)
    print('BATCH_EXIT',results,flush=True)
    return int(any(results.values()))


if __name__=='__main__':
    raise SystemExit(main())
