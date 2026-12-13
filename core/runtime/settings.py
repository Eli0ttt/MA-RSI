"""Read experiment settings from the project environment file."""
import math
import os

from core.paths import ROOT


def validate_env(stream):
    from dotenv.parser import parse_stream
    for binding in parse_stream(stream):
        if binding.error:
            raise ValueError(f'Invalid experiment.env statement near line {binding.original.line}')


def load_experiment():
    from dotenv import load_dotenv

    path = ROOT/'env'/'experiment.env'
    if not path.is_file():
        raise ValueError('Create env/experiment.env from env/experiment.env.example')
    with path.open(encoding='utf8') as stream:
        validate_env(stream)
    load_dotenv(path, override=True)


def required(name):
    value = os.environ.get(name, '').strip()
    if not value:
        raise ValueError(f'Set {name} in env/experiment.env')
    return value


def integer(name, minimum=1):
    value = int(required(name))
    if value < minimum:
        raise ValueError(f'{name} must be at least {minimum}')
    return value


def seconds(name, minimum=0):
    value = float(required(name))
    if not math.isfinite(value) or value <= minimum:
        raise ValueError(f'{name} must be finite and greater than {minimum}')
    return value


def step_limits():
    return {role:integer(f'MA_RSI_{role.upper()}_MAX_STEPS') for role in ('agent','writer')}


def inventory_check_timeout():
    return integer('MA_RSI_INVENTORY_CHECK_TIMEOUT_SEC')


def version_limit(profile):
    return integer(f'MAX_VALID_VERSIONS_{profile.upper()}', minimum=2)


def context_chars():
    return integer('MA_RSI_CONTEXT_CHARS',minimum=0) if 'MA_RSI_CONTEXT_CHARS' in os.environ else 0
