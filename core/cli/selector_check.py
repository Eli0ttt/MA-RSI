"""Check a saved formal run's selector menu with one live model call."""
import argparse
import json
from pathlib import Path

from core.runtime.settings import load_experiment
from core.search.evolution import plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args=parser.parse_args()
    load_experiment()
    proposal=plan(args.run, audit=True)
    print(json.dumps({key:proposal[key] for key in ('kind','parent','diff','prediction')},
                     ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
