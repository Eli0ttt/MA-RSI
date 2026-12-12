"""Resolve provider-qualified model IDs. Secrets never appear in receipts."""
from dataclasses import dataclass
import os
from urllib.parse import urlsplit

from core.runtime.settings import required

PROVIDERS = ('bigai','ustc','openrouter')


@dataclass(frozen=True)
class Route:
    provider: str
    model: str

    @property
    def id(self):
        return f'{self.provider}:{self.model}'

    @property
    def url(self):
        name = self.provider.upper()+'_BASE_URL'
        value = required(name).rstrip('/')
        parsed = urlsplit(value)
        if (parsed.scheme not in ('https','http') or not parsed.hostname
                or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment):
            raise ValueError(f'Invalid {name}')
        return value

    def api_key(self):
        return required(self.provider.upper()+'_API_KEY')


def entries(value):
    return tuple(part.strip() for part in value.split(',') if part.strip())


def catalog():
    return {provider:entries(os.environ.get(provider.upper()+'_MODELS','')) for provider in PROVIDERS}


def resolve(value):
    available = catalog()
    choice = value.strip()
    if ':' in choice:
        provider, model = choice.split(':',1)
        provider = provider.lower()
        if provider == 'openai':  # Historical MA-RSI artifacts used this prefix for BIGAI.
            provider = 'bigai'
        if model in available.get(provider,()):
            return Route(provider,model)
        raise ValueError(f'Model {choice!r} is missing from the provider catalog')
    matches = [Route(provider,choice) for provider,models in available.items() if choice in models]
    if len(matches) != 1:
        raise ValueError(f'Model {choice!r} must have one catalog match. Use provider:model to disambiguate.')
    return matches[0]


def model_pool():
    routes = tuple(resolve(value).id for value in entries(required('MODEL_POOL')))
    if not routes:
        raise ValueError('MODEL_POOL must contain at least one model')
    if len(set(routes)) != len(routes):
        raise ValueError('MODEL_POOL contains duplicates')
    return routes


def seed_model():
    return resolve(required('START_MODEL')).id


def meta_model():
    return resolve(required('META_MODEL')).id


def public_routes(require_keys=False):
    routes = {}
    for model in (*model_pool(),seed_model(),meta_model()):
        route = resolve(model)
        routes[route.id] = route.url
        if require_keys:
            route.api_key()
    return routes


def seed_document(config):
    for node in config['agents'].values():
        if node['model_id'] != '${START_MODEL}':
            raise ValueError('Starting MAS must use the configured START_MODEL placeholder')
        node['model_id'] = seed_model()
    return config
