"""Validate settings and optionally test only the provider requested by the operator."""
import argparse
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from core.cli.run import qualification_settings
from core.paths import ROOT
from core.runtime.providers import PROVIDERS, resolve
from core.runtime.settings import load_experiment, validate_env


def repair_ustc_quote(path):
    """Close only the observed unterminated key, preserving all other bytes."""
    from io import StringIO
    raw=path.read_bytes()
    text=raw.decode('utf8')
    fixed,n=re.subn(r"(?m)^(USTC_API_KEY[ \t]*=[ \t]*'[^'\s#\\\"]+)(?=\r?\nUSTC_MODELS[ \t]*=)",r"\1'",text)
    validate_env(StringIO(fixed))
    if n==0:
        print('ENV_ALREADY_VALID')
        return
    if n!=1 or len(re.findall(r'(?m)^USTC_API_KEY\s*=',text))!=1:
        raise ValueError('Ambiguous USTC key declaration')
    replace_config(path,raw,fixed)
    print('USTC_QUOTE_FIXED')


def replace_config(path,raw,fixed):
    if path.is_symlink():
        raise ValueError('Refusing to replace a symlink')
    with NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        tmp=Path(stream.name)
        stream.write(fixed.encode('utf8'))
    try:
        if path.read_bytes()!=raw:
            raise ValueError('Settings changed during repair')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def enable_search(path):
    from io import StringIO
    from dotenv import dotenv_values
    keys=('MAS_PARTNER_MODEL','MAS_EXPLORATION_TRIALS','MAS_POLICY')
    raw=path.read_bytes()
    text=raw.decode('utf8')
    validate_env(StringIO(text))
    actual=dotenv_values(stream=StringIO(text),interpolate=False)
    defaults=dotenv_values(ROOT/'env/experiment.env.example',interpolate=False)
    missing=[key for key in keys if key not in actual]
    if missing:
        replace_config(path,raw,text.rstrip('\n')+'\n'+''.join(f'{key}={defaults[key]}\n' for key in missing))
    print('SEARCH_SETTINGS_ADDED',missing)


def probe(pool, provider):
    from vendor.agent_engine.src.models.model import OpenAIModel
    selected=[m for m in pool if resolve(m).provider==provider]
    if not selected:
        raise SystemExit('Requested provider has no active models')
    failed=[]
    for name in selected:
        try:
            model=OpenAIModel(name,max_tokens=256,temperature=0.2,top_p=1.0)
            value=model._call_openai_api([dict(role='user',content='Return only the word OK.')])
            if value.strip().upper()!='OK':
                raise ValueError('Unexpected or empty response')
        except Exception as exc:
            print('PROBE_FAILED',name,type(exc).__name__,getattr(exc,'status_code',None),flush=True)
            failed.append(name)
        else:
            print('PROBE_OK',name,flush=True)
    if failed:
        raise SystemExit('Provider probe failed for '+', '.join(failed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','repair-ustc-quote','probe','enable-search'))
    parser.add_argument('--provider',choices=PROVIDERS)
    args=parser.parse_args()
    if args.action=='repair-ustc-quote':
        return repair_ustc_quote(ROOT/'env'/'experiment.env')
    if args.action=='enable-search':
        enable_search(ROOT/'env/experiment.env')
    load_experiment()
    config=qualification_settings(require_keys=True)
    print('CONFIG_OK',config['model_pool'],'requests',config['request_policy'],
          'versions',config['version_limits'],'context_chars',config['context_chars'])
    print('SEARCH',config['mas_policy'],config['partner_model'],'exploration_trials',config['exploration_trials'])
    if args.action=='probe':
        if not args.provider:
            parser.error('Choose a provider explicitly')
        probe(config['model_pool'],args.provider)


if __name__=='__main__':
    main()
