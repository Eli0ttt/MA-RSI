"""Place the public split and older task checkouts without mixing their files."""
import argparse
import filecmp
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1] / 'rsi_exam_tasks'
OLD = {'cxr_ood_triage_policy','game2048_policy_search','qec_decoder_arena'}


def same_tree(a,b):
    def inventory(root):
        return {p.relative_to(root):p for p in root.rglob('*')}
    left,right=inventory(a),inventory(b)
    if left.keys()!=right.keys():
        return False
    for key,p in left.items():
        q=right[key]
        if p.is_symlink() or q.is_symlink() or p.stat().st_mode!=q.stat().st_mode:
            return False
        if p.is_dir() and q.is_dir():
            continue
        if not (p.is_file() and q.is_file() and filecmp.cmp(p,q,shallow=False)):
            return False
    return True


def migrate(root):
    manifest=json.loads((root/'public_manifest.json').read_text())
    splits={name:split for split,names in manifest['tasks'].items() for name in names}
    plan=[]
    for src in sorted(root.iterdir()):
        if not src.is_dir() or src.name in ('train','test'):
            continue
        if src.is_symlink() or not (src/'task.toml').is_file() or src.name not in splits.keys() | OLD:
            raise ValueError(f'Unclassified directory; no moves performed: {src}')
        split=splits.get(src.name,'train')
        active=root/split/src.name
        if src.name in splits and not active.is_dir():
            raise ValueError(f'Missing pinned public copy: {active}')
        duplicate=active.is_dir() and same_tree(src,active)
        dst=root/split/'_historical'/src.name
        if not duplicate and dst.exists():
            raise FileExistsError(dst)
        plan.append((src,dst,duplicate))
    for src,dst,duplicate in plan:
        if duplicate:
            shutil.rmtree(src)
            print('deduplicated',src.name)
        else:
            dst.parent.mkdir(exist_ok=True)
            src.rename(dst)
            print('moved',dst.relative_to(root))
    print('TASK_LAYOUT_OK')


if __name__=='__main__':
    migrate(ROOT)
