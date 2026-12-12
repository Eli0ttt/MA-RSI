"""Locations and short-lived filesystem guards for experiment outputs."""
from contextlib import contextmanager
import fcntl
import os

from core.paths import OUTPUTS, TMP


def batch_directory(root, split, profile, number, *, with_memory=False):
    group = 'train' if split == 'train' else 'test_wi' if with_memory else 'test_wo'
    batch = root / group / f'{number:02d}'
    return batch if profile == 'formal' else batch / profile


def task_log(batch, task):
    relative = batch.relative_to(OUTPUTS) if batch.is_relative_to(OUTPUTS) else batch.name
    return TMP/'logs'/relative/(task+'.log')


def run_key(protocol):
    task = protocol['task']
    number = protocol['replicate']
    if protocol['split'] == 'train' and protocol['profile'] == 'formal':
        return f'train_{task}_{number:02d}'
    return f'{task}_r{number:02d}'


def train_runs(root, profile):
    # Batch input can be an entire Train group or a single numbered batch.
    group = root / 'train' if (root / 'train').is_dir() else root
    if profile == 'smoke' and (group / profile).is_dir():
        group = group / profile
    for path in sorted(group.iterdir()):
        if (path / 'protocol.yaml').is_file():
            yield path
        elif path.is_dir() and path.name.isdecimal():
            batch = path if profile == 'formal' else path / profile
            if batch.is_dir():
                yield from (run for run in sorted(batch.iterdir()) if (run / 'protocol.yaml').is_file())


@contextmanager
def directory_guard(path, *, nonblocking=False):
    """Protect a write using the directory inode without leaving a lock file."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield
    finally:
        os.close(fd)
