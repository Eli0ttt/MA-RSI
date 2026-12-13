"""Uniform wall-clock deadlines, bounded retries, and metadata-only request logs."""
import asyncio
import json
import os
import threading
import time
import uuid

from core.runtime.providers import resolve
from core.runtime.settings import integer, seconds


def output_limit():
    limit = int(os.environ.get('ARB_OUTPUT_TOKEN_LIMIT', '500000'))
    if not 0 < limit <= 500000:
        raise ValueError('ARB_OUTPUT_TOKEN_LIMIT must be in 1..500000')
    return limit


class OutputMeter:
    """One worker per task. Hold the lock for bookkeeping only, never across I/O."""
    def __init__(self, limit):
        self.limit = limit
        self.charged = 0
        self.pending = 0
        self.lock = threading.Lock()

    def reserve(self, requested):
        with self.lock:
            amount = min(requested, self.limit-self.charged-self.pending)
            if amount <= 0:
                raise RuntimeError('Task output token budget exhausted or reserved')
            self.pending += amount
            return amount

    def settle(self, amount, reported):
        with self.lock:
            self.pending -= amount
            self.charged += reported if type(reported) is int and reported >= 0 else amount

    def snapshot(self):
        with self.lock:
            return dict(limit=self.limit, charged=self.charged, pending=self.pending,
                        available=max(0, self.limit-self.charged-self.pending))


_meter = None


def start_meter(limit):
    global _meter
    _meter = OutputMeter(limit)
    return _meter


def budget_snapshot():
    return _meter.snapshot() if _meter is not None else None


def request_policy():
    return dict(timeout_s=seconds('MODEL_REQUEST_TIMEOUT_SEC'),
                connect_timeout_s=seconds('MODEL_CONNECT_TIMEOUT_SEC'),
                max_retries=integer('MODEL_REQUEST_MAX_RETRIES', minimum=0),
                backoff_s=integer('MODEL_RETRY_BACKOFF_SEC', minimum=0))


def remaining_time():
    deadline = os.environ.get('MA_RSI_WORKER_DEADLINE')
    return max(0., float(deadline)-time.monotonic()) if deadline else float('inf')


def retryable_error(exc):
    from openai import APIConnectionError

    status = getattr(exc,'status_code',None)
    return isinstance(exc,(TimeoutError,APIConnectionError)) or status in (408,409,429) or (
        isinstance(status,int) and status>=500)


async def complete_async(model_id, messages, *, role, on_request=None, **parameters):
    from openai import AsyncOpenAI, DEFAULT_TIMEOUT

    route = resolve(model_id)
    policy = request_policy()
    call_id = uuid.uuid4().hex[:14]
    prompt_chars = sum(len(str(message.get('content',''))) for message in messages)
    attempts = policy['max_retries']+1
    async with AsyncOpenAI(base_url=route.url, api_key=route.api_key(), max_retries=0) as client:
        for attempt in range(1, attempts+1):
            limit = min(remaining_time(),policy['timeout_s'])
            if limit<=0:
                raise TimeoutError('Run budget exhausted before model request')
            event = dict(call=call_id, provider=route.provider, model=route.model, role=role,
                         request=attempt, max_requests=attempts, limit_s=limit, prompt_chars=prompt_chars)
            if _meter is not None:
                reserved = _meter.reserve(parameters['max_tokens'])
                event['reserved_tokens'] = reserved
            print('model_request_start '+json.dumps(event),flush=True)
            if on_request:
                on_request()
            started = time.monotonic()
            try:
                timeout = type(DEFAULT_TIMEOUT)(limit, connect=min(limit,policy['connect_timeout_s']))
                options = dict(parameters, max_tokens=reserved) if _meter is not None else parameters
                async with asyncio.timeout(limit):
                    result = await client.chat.completions.create(model=route.model,messages=messages,
                                                                    timeout=timeout,**options)
            except Exception as exc:
                if _meter is not None:
                    _meter.settle(reserved, None)
                status = getattr(exc,'status_code',None)
                delay = policy['backoff_s']
                retry = retryable_error(exc) and attempt<attempts and remaining_time()>delay
                print('model_request_error '+json.dumps(dict(event, elapsed_s=time.monotonic()-started,
                      error=type(exc).__name__, http_status=status,
                      request_id=getattr(exc,'request_id',None), retry=retry)),flush=True)
                if not retry:
                    if isinstance(exc,TimeoutError):
                        raise TimeoutError(f'Model request timed out after {limit:.1f}s') from exc
                    raise
                await asyncio.sleep(delay)
            else:
                usage = getattr(result,'usage',None)
                if _meter is not None:
                    _meter.settle(reserved, getattr(usage,'completion_tokens',None))
                    event['budget'] = budget_snapshot()
                event['finish_reason'] = getattr(result.choices[0], 'finish_reason', None) if result.choices else None
                details = getattr(usage,'completion_tokens_details',None)
                print('model_request_done '+json.dumps(dict(event, elapsed_s=time.monotonic()-started,
                      prompt_tokens=getattr(usage,'prompt_tokens',None),
                      completion_tokens=getattr(usage,'completion_tokens',None),
                      reasoning_tokens=getattr(details,'reasoning_tokens',None),
                      request_id=getattr(result,'_request_id',None))),flush=True)
                return result


def complete(model_id, messages, **options):
    return asyncio.run(complete_async(model_id,messages,**options))
