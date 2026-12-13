"""Distill transferable experience from completed Train attempts."""
import argparse
from pathlib import Path

from core.cli.run import settings
from core.experience.transfer import build
from core.search.protocol import PROFILES
from core.runtime.settings import load_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--profile', choices=PROFILES, default='formal')
    args = parser.parse_args()
    if args.out is None:
        root=args.batch/'smoke' if args.profile=='smoke' and (args.batch/'smoke').is_dir() else args.batch
        args.out=root/'experience.json'
    load_experiment()
    settings(require_key=True)
    document = build(args.batch,args.out,args.profile)
    print(f"FROZEN_EXPERIENCE path={args.out} skills={len(document['skills'])} "
          f"templates={len(document['templates'])}")


if __name__ == '__main__':
    main()
