"""Migrate the existing private experiment environment without printing its keys."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile

from dotenv import dotenv_values

from core.paths import ROOT, TMP
from core.runtime.providers import public_routes
from core.runtime.requests import request_policy
from core.runtime.settings import load_experiment, version_limit

PRIVATE = ROOT/'env'/'experiment.env'
TEMPLATE = PRIVATE.with_suffix('.env.example')


def write_private(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False) as file:
        file.write(text)
        temporary = Path(file.name)
    temporary.replace(path)


def migrate():
    old = dotenv_values(PRIVATE) if PRIVATE.is_file() else {}
    if old and 'BIGAI_MODELS' in old:
        print('Experiment environment already uses provider catalogs')
        return
    defaults = TEMPLATE.read_text()
    keep = {key:old.get(key) for key in ('MODEL_POOL','META_MODEL','BIGAI_API_KEY','OPENROUTER_API_KEY',
                                        'USTC_API_KEY','HARBOR_BIN','RSI_SEALED_TASKS_ROOT')}
    keep['BIGAI_API_KEY'] = keep['BIGAI_API_KEY'] or old.get('OPENAI_API_KEY')
    lines = []
    for line in defaults.splitlines():
        name = re.match(r'^([A-Z_]+)=',line)
        if name and keep.get(name[1]):
            line = name[1]+'='+json.dumps(keep[name[1]],ensure_ascii=False)
        lines.append(line)
    if PRIVATE.is_file():
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        backup = TMP/f'experiment.env.before-providers-{timestamp}'
        write_private(backup,PRIVATE.read_text())
        print('Previous private settings copied to tmp/')
    write_private(PRIVATE,'\n'.join(lines)+'\n')
    os.chmod(PRIVATE,0o600)
    print('Configured env/experiment.env. Fill the missing keys locally before enabling their models.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('migrate','check'))
    args=parser.parse_args()
    if args.action=='migrate':
        migrate()
    else:
        load_experiment()
        public_routes(require_keys=True)
        policy=request_policy()
        print(f"CONFIG_OK model_routes={len(public_routes())} timeout_s={policy['timeout_s']:g} "
              f"max_requests={policy['max_retries']+1} smoke={version_limit('smoke')} formal={version_limit('formal')}")


if __name__=='__main__':
    main()
