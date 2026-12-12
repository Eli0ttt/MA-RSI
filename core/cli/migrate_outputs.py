"""Move legacy MA-RSI outputs into numbered batches without overwriting runs."""
import argparse
from pathlib import Path

from core.experience.observation import read
from core.paths import OUTPUTS, TMP
from core.runtime.layout import batch_directory, directory_guard, run_key
from core.runtime.results import sync_results
from core.search.protocol import read_protocol


def migration_plan(root, archive):
    legacy_batches = [root, *sorted(p for p in root.glob('*_v2_*') if p.is_dir())]
    moves = []
    runs = []
    for old_batch in legacy_batches:
        destinations = {}
        for old in sorted(old_batch.iterdir()):
            if not (old/'protocol.yaml').is_file():
                continue
            protocol = read_protocol(old)
            state = read(old/'run.json')
            if state['status'] not in ('completed','partial'):
                raise ValueError(f'Run is not stopped: {old}')
            batch = batch_directory(root,protocol['split'],protocol['profile'],protocol['replicate'],
                                    with_memory=bool(protocol.get('memory_sha256')))
            new = batch/protocol['task']
            moves.append((old,new))
            runs.append(new)
            destinations[old.name] = batch/'hidden'
        # After a successful directory rename, a retry can still recover pending aggregate moves.
        for group in ('train','test_wi','test_wo'):
            for protocol_path in root.glob(f'{group}/*/**/protocol.yaml'):
                run = protocol_path.parent
                protocol = read_protocol(run)
                formal_train = protocol['split']=='train' and protocol['profile']=='formal'
                expected = root if formal_train else root / f"{protocol['split']}_v2_{protocol['profile']}"
                if expected == old_batch:
                    key = run_key(protocol)
                    previous = destinations.setdefault(key,run.parent/'hidden')
                    if previous != run.parent/'hidden' and (old_batch/'hidden'/f'{key}.submission.json').exists():
                        raise ValueError(f'Ambiguous legacy hidden receipt for {key} in {old_batch}')
                    runs.append(run)
        old_hidden = old_batch/'hidden'
        if old_hidden.is_dir():
            for marker in sorted(old_hidden.glob('*.submission.json')):
                key = marker.name.removesuffix('.submission.json')
                receipt = old_hidden/f'{key}.result.json'
                target = destinations.get(key)
                if target is None or not (receipt.is_file() or (target/receipt.name).is_file()):
                    raise ValueError(f'Complete or archive the unfinished hidden submission before migration: {marker}')
                if receipt.is_file():
                    moves.append((receipt,target/receipt.name))
                moves.append((marker,target/marker.name))
            for path in sorted(old_hidden.iterdir()):
                if path.name.endswith(('_public_plan.json','_hidden_summary.json','.lock')):
                    moves.append((path,archive/path.relative_to(root)))
        for key,target in destinations.items():
            prefix = 'formal-'+key.replace('_','-')+'-'
            for folder in ('harbor-jobs','submissions'):
                moves.extend((path,target/folder/path.name)
                             for path in sorted((old_batch/folder).glob(prefix+'*')))
            log = old_batch/f'{key}.harbor.log'
            if log.is_file():
                moves.append((log,target/log.name))
        for path in sorted(old_batch.iterdir()):
            if path.is_file() and (path.name in ('batch_summary.json','results.csv') or path.suffix=='.lock'):
                moves.append((path,archive/path.relative_to(root)))
    targets = set()
    for _,target in moves:
        if target.exists() or target in targets:
            raise FileExistsError(f'Migration destination already exists: {target}')
        targets.add(target)
    return moves,list(dict.fromkeys(runs))


def migrate(root, archive, apply=False):
    moves,runs = migration_plan(root,archive)
    for source,target in moves:
        print(f'{source} -> {target}')
    if apply:
        for source,target in moves:
            target.parent.mkdir(parents=True,exist_ok=True)
            source.rename(target)
        for run in runs:
            sync_results(run)
        for batch in [root, *sorted(root.glob('*_v2_*'))]:
            for folder in ('hidden','harbor-jobs','submissions'):
                path = batch/folder
                if path.is_dir() and not any(path.iterdir()):
                    path.rmdir()
            if batch!=root and batch.is_dir() and not any(batch.iterdir()):
                batch.rmdir()
    print(f'{"Moved" if apply else "Planned"} {len(moves)} paths')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs',type=Path,default=OUTPUTS)
    parser.add_argument('--archive',type=Path,default=TMP/'legacy-output-indexes')
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args()
    root=args.outputs.resolve()
    with directory_guard(root, nonblocking=True):
        migrate(root,args.archive.resolve(),args.apply)


if __name__=='__main__':
    main()
