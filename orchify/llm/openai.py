import json
import asyncio
import hashlib
import os
import random
import ssl
import httpx
from urllib.parse import urlsplit

from typing import AsyncGenerator, Any, Optional, Literal

from orchify.llm.base import Chunk, FinalStatus, Response, LLMInterface
from orchify.env import req_key, req_url, req_model
from orchify.backend import orchify_web_backend
from orchify.models import is_reasoning, supports_prompt_cache


RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
_MAX_RETRY_DELAY = 30.0


def _prompt_cache_key(model: str, messages: list) -> str:
    '''Derive a stable prompt-cache key from the leading system prompt.

    Args:
        model (str): Model id, mixed into the hash so two models never share
            a cache key.
        messages (list): Chat messages; the first ``system`` message (or the
            first message when there is none) is hashed.

    Returns:
        str: A 32-character hexadecimal cache key.
    '''
    text = ''
    for message in messages or []:
        if str(message.get('role')) == 'system':
            text = str(message.get('content') or '')
            break
    if not text and messages:
        text = str(messages[0].get('content') or '')
    digest = hashlib.sha1(f'{model}|{text}'.encode('utf-8')).hexdigest()
    return digest[:32]


def _read_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw or raw.strip() == '':
        return default
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _read_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw or raw.strip() == '':
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _is_retryable(exc: Exception) -> bool:
    '''429/5xx and any transport error (including timeouts) are transient.'''
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    if isinstance(exc, httpx.TransportError):
        return True
    # Some transports surface TLS/connection failures unwrapped (e.g. a proxy
    # resetting a connection: ssl.SSLError "DECRYPTION_FAILED_OR_BAD_RECORD_MAC").
    return isinstance(exc, (ssl.SSLError, ConnectionError, TimeoutError))


def _retry_delay(attempt: int, exc: Exception) -> float:
    '''Exponential backoff, honoring a Retry-After header when the server sent one.'''
    response = getattr(exc, 'response', None)
    if response is not None:
        raw = response.headers.get('Retry-After')
        if raw:
            try:
                return max(0.0, min(float(raw), _MAX_RETRY_DELAY))
            except (TypeError, ValueError):
                pass
    backoff = _read_float_env('ORCHIFY_LLM_RETRY_BACKOFF', 0.5)
    return min(backoff * (2 ** attempt), _MAX_RETRY_DELAY)


def _jitter(delay: float) -> float:
    '''Scatter concurrent retries by up to ``ORCHIFY_RETRY_JITTER`` (default 25%).'''
    if delay <= 0:
        return delay
    fraction = min(_read_float_env('ORCHIFY_RETRY_JITTER', 0.25), 1.0)
    if fraction <= 0:
        return delay
    return min(_MAX_RETRY_DELAY,
               delay * (1.0 - fraction + 2.0 * fraction * random.random()))


class OpenAICompat(LLMInterface):
    '''LLM backend for any OpenAI-compatible chat API.

    Reads ``API_KEY`` (or ``OPENAI_API_KEY``), ``BASE_URL`` and ``MODEL_ID``
    from the environment and streams ``/chat/completions`` responses, mapping
    provider SSE chunks onto :class:`Chunk` and :class:`FinalStatus`.

    Attributes:
        api_key (str): Bearer token sent with each request.
        base_url (str): API base URL.
        url (str): Path appended to ``base_url`` (``/chat/completions``).
    '''

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        '''Create the backend.

        Args:
            api_key (Optional[str]): API key; defaults to ``API_KEY`` (or
                ``OPENAI_API_KEY``) from the environment.
            base_url (Optional[str]): API root; defaults to ``BASE_URL`` from the
                environment, then to 'https://api.openai.com/v1'.
        '''
        super().__init__()
        self.api_key  = api_key if api_key is not None else req_key()
        self.base_url = base_url if base_url is not None else req_url('https://api.openai.com/v1')
        self.url = '/chat/completions'
        self._loopback = urlsplit(self.base_url).hostname in ('127.0.0.1', '::1', 'localhost')

    @property
    def full_url(self) -> str:
        '''Return the configured chat-completions URL.

        Returns:
            str: ``base_url`` with ``/chat/completions`` appended once.
        '''
        return f'{self.base_url}{self.url}'

    def _build_payload(
        self,
        messages: list[dict],
        model: str,
        tools: Optional[list[dict]],
        temperature: float,
        top_p: float,
        json_format: bool,
        max_tokens: Optional[int],
        thinking: Literal['disabled', 'enabled', 'auto'],
        effort: Literal['minimal', 'low', 'medium', 'high', 'xhigh'],
        extra_data: Optional[dict],
    ) -> dict:
        if isinstance(thinking, bool):
            thinking = 'enabled' if thinking else 'disabled'
        elif thinking in ('disable', 'off', 'false'):
            thinking = 'disabled'
        elif thinking in ('on', 'true'):
            thinking = 'enabled'

        data = {
            'model': model,
            'messages': messages,
            'stream': True,
            'stream_options': {'include_usage': True},
        }

        if tools:
            data['tools'] = tools

        is_deepseek = 'api.deepseek.com' in self.base_url or 'deepseek' in model.lower()
        is_openai_reasoning = is_reasoning(model) and not is_deepseek
        if not is_openai_reasoning:
            data['temperature'] = temperature
            data['top_p'] = top_p

        if json_format:
            if isinstance(json_format, dict):
                schema = dict(json_format)
                name = str(schema.pop('name', '') or 'response')
                strict = bool(schema.pop('strict', True))
                if 'schema' in schema and isinstance(schema['schema'], dict):
                    schema = schema['schema']
                data['response_format'] = {
                    'type': 'json_schema',
                    'json_schema': {'name': name, 'strict': strict, 'schema': schema},
                }
            else:
                data['response_format'] = {'type': 'json_object'}

        if max_tokens is not None:
            # o1/o3 reject ``max_tokens``; they only accept the newer name.
            data['max_completion_tokens' if is_openai_reasoning else 'max_tokens'] = max_tokens

        if is_openai_reasoning:
            if thinking != 'disabled':
                effort_map = {
                    'minimal': 'low',
                    'low': 'low',
                    'medium': 'medium',
                    'high': 'high',
                    'xhigh': 'high'
                }
                data['reasoning_effort'] = effort_map.get(effort, 'medium')
        elif (self.base_url.rstrip('/') == 'https://api-inference.modelscope.cn/v1'
              and model.lower() == 'qwen/qwen3.8-27b'):
            if thinking in ('enabled', 'disabled'):
                data['enable_thinking'] = thinking == 'enabled'
        elif (self._loopback
              and 'nemotron-3.5-bolt-e4b' in model.lower()):
            if thinking in ('enabled', 'disabled'):
                data['chat_template_kwargs'] = {'enable_thinking': thinking == 'enabled'}
        elif is_deepseek:
            ds_thinking_type = 'adaptive' if thinking == 'auto' else thinking
            data['thinking'] = {'type': ds_thinking_type}
        else:
            if thinking in ('enabled', 'disabled'):
                data['thinking'] = {'type': thinking}

        if extra_data:
            data.update(extra_data)

        # ``prompt_cache=True`` asks the adapter to derive a stable cache key from
        # the system prompt, so repeated prefixes bill at the cache rate.
        if data.pop('prompt_cache', None) and supports_prompt_cache(model):
            data.setdefault('prompt_cache_key', _prompt_cache_key(model, messages))

        return data

    def missing_credentials(self) -> Optional[str]:
        '''Report a missing API key before any request is attempted.

        Returns:
            Optional[str]: None when a key is configured, otherwise a message
            naming the environment variable and the alternatives.
        '''
        if self.api_key or self._loopback:
            return None
        return (
            'No API key configured: set API_KEY (or OPENAI_API_KEY) in the environment '
            'or .env, pass api_key=OpenAICompat(api_key=...), or use '
            'orchify.testing.FakeLLM for offline runs. Check the setup with '
            '`python -m orchify doctor`.'
        )

    async def _resilient_lines(self, url: str, headers: dict, data: dict) -> AsyncGenerator[str, None]:
        '''Stream response lines, retrying transient failures.

        A retry is safe only while nothing has been streamed yet (the caller has
        seen no partial content): connect errors, timeouts before the first line and
        error statuses such as 429 or 503 all qualify. A connection that dies
        mid-answer is raised as-is, because the caller already consumed part of the
        answer and a silent replay could duplicate output.

        ``ORCHIFY_LLM_MAX_RETRIES`` (default 2) and ``ORCHIFY_LLM_RETRY_BACKOFF``
        (default 0.5 seconds, exponential) control this; a ``Retry-After`` header
        wins over the backoff.

        Args:
            url (str): Chat-completions URL.
            headers (dict): Request headers.
            data (dict): JSON request body.

        Yields:
            str: Non-empty response lines from the stream.
        '''
        attempt = 0
        while True:
            produced = False
            try:
                async for line in orchify_web_backend.post_stream_async(url, headers=headers, json_data=data):
                    produced = True
                    yield line
                return
            except (httpx.HTTPStatusError, httpx.TransportError, ssl.SSLError,
                    ConnectionError, TimeoutError) as exc:
                max_retries = _read_int_env('ORCHIFY_LLM_MAX_RETRIES', 2)
                if produced or attempt >= max_retries or not _is_retryable(exc):
                    raise
                delay = _jitter(_retry_delay(attempt, exc))
                from orchify._meter import note_retry
                note_retry()
                attempt += 1
                if delay > 0:
                    await asyncio.sleep(delay)

    async def _core_request(
        self,
        messages: list[dict],
        model: Optional[str] = None,
        tools: Optional[list[dict]] = None,
        temperature: float = 0.7,
        top_p: float = 1.0,
        json_format: bool = False,
        max_tokens: Optional[int] = None,
        thinking: Literal['disabled', 'enabled', 'auto'] = 'auto',
        effort: Literal['minimal', 'low', 'medium', 'high', 'xhigh'] = 'medium',
        extra_data: Optional[dict] = None,
    ) -> AsyncGenerator[Response, None]:
        model = model or req_model('gpt-4o')
        headers = {
            **({'Authorization': f'Bearer {self.api_key}'} if self.api_key else {}),
            'Content-Type': 'application/json'
        }
        data = self._build_payload(messages, model, tools, temperature, top_p,
                                   json_format, max_tokens, thinking, effort, extra_data)

        total_content = ''
        total_cot_content = ''
        tool_calls_map = {}
        arg_parts: dict[int, list] = {}
        dirty_args: set = set()
        finish_reason = ''

        completion_tokens = 0
        prompt_tokens = 0
        cache_read = None
        prompt_cache_hit_tokens = 0
        prompt_cache_miss_tokens = 0
        total_tokens = 0

        has_cot = False
        cot_ended = False

        def tool_calls_snapshot() -> list:
            # Join streamed argument fragments only when a snapshot is taken.
            # A list plus one join is far cheaper than re-concatenating a
            # growing string on every fragment.
            while dirty_args:
                idx = dirty_args.pop()
                tool_calls_map[idx]['function']['arguments'] = ''.join(arg_parts[idx])
            return list(tool_calls_map.values())

        def make_chunk(content_total: str, cot_total: str, **kwargs) -> Response:
            # The accumulators are passed in rather than captured: a closure
            # cell would force every ``+=`` below to copy the whole string,
            # turning long streams into O(n^2) work.
            return Response(
                current_chunk=Chunk(
                    total_content=content_total,
                    total_cot_content=cot_total,
                    total_tool_call=tool_calls_snapshot(),
                    **kwargs
                ),
                is_final=False
            )

        try:
            stream_gen = self._resilient_lines(self.full_url, headers, data)
            async for line_bytes in stream_gen:
                if not line_bytes:
                    continue

                line_str = line_bytes.decode('utf-8') if isinstance(line_bytes, bytes) else line_bytes
                # Accept both ``data: {...}`` and the legal SSE form ``data:{...}``.
                if not line_str.startswith('data:'):
                    continue

                raw_data = line_str[5:].strip()
                if raw_data == '[DONE]':
                    break

                try:
                    chunk = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue

                usage = chunk.get('usage')
                if usage:
                    prompt_tokens = usage.get('prompt_tokens', 0)
                    completion_tokens = usage.get('completion_tokens', 0)
                    total_tokens = usage.get('total_tokens', 0)

                    prompt_details = usage.get('prompt_tokens_details') or {}
                    cache_read = prompt_details.get('cached_tokens')
                    if cache_read is None:
                        cache_read = usage.get('prompt_cache_hit_tokens')
                    prompt_cache_hit_tokens = cache_read or 0

                    prompt_cache_miss_tokens = usage.get('prompt_cache_miss_tokens')
                    if prompt_cache_miss_tokens is None:
                        prompt_cache_miss_tokens = max(0, prompt_tokens - prompt_cache_hit_tokens)

                choices = chunk.get('choices', [])
                if not choices:
                    continue

                choice_finish = choices[0].get('finish_reason')
                if choice_finish:
                    finish_reason = choice_finish

                delta = choices[0].get('delta', {})

                cot_chunk = delta.get('reasoning_content') or delta.get('reasoning') or ""
                content_chunk = delta.get('content') or ""

                tool_calls_delta = delta.get('tool_calls', [])
                is_assembly_tool = False
                assembly_chunk = ""

                if tool_calls_delta:
                    is_assembly_tool = True
                    for tool_call in tool_calls_delta:
                        idx = tool_call.get('index')
                        if idx is None:
                            continue

                        if idx not in tool_calls_map:
                            tool_calls_map[idx] = {
                                'id': '',
                                'type': 'function',
                                'function': {'name': '', 'arguments': ''}
                            }

                        if tool_call.get('id'):
                            tool_calls_map[idx]['id'] = tool_call['id']
                        if tool_call.get('type'):
                            tool_calls_map[idx]['type'] = tool_call['type']

                        func_delta = tool_call.get('function', {})
                        if func_delta.get('name'):
                            tool_calls_map[idx]['function']['name'] += func_delta['name']
                        if func_delta.get('arguments'):
                            arg_part = func_delta['arguments']
                            arg_parts.setdefault(idx, []).append(arg_part)
                            dirty_args.add(idx)
                            assembly_chunk += arg_part

                if cot_chunk:
                    total_cot_content += cot_chunk
                if content_chunk:
                    total_content += content_chunk

                is_cot_end = False
                if cot_chunk:
                    has_cot = True
                elif has_cot and not cot_ended:
                    is_cot_end = True
                    cot_ended = True

                if is_cot_end:
                    yield make_chunk(total_content, total_cot_content, is_cot=False, content="", is_cot_end=True)
                    is_cot_end = False

                if cot_chunk:
                    yield make_chunk(total_content, total_cot_content, is_cot=True, content=cot_chunk)

                if content_chunk:
                    yield make_chunk(total_content, total_cot_content, is_cot=False, content=content_chunk,
                                     is_cot_end=is_cot_end)

                if is_assembly_tool and not (cot_chunk or content_chunk):
                    yield make_chunk(total_content, total_cot_content, is_cot=False, content="",
                                     is_assembly_tool=True, assembly_chunk=assembly_chunk,
                                     is_cot_end=is_cot_end)

            if has_cot and not cot_ended:
                yield make_chunk(total_content, total_cot_content, is_cot=False, content="", is_cot_end=True)
        except httpx.HTTPStatusError as e:
            try:
                error_detail = e.response.json()
            except Exception:
                try:
                    error_detail = e.response.text
                except Exception:
                    error_detail = ""
            error_msg = f"HTTP Error '{e.response.status_code}': {e}"
            if error_detail:
                error_msg += f' | Response detail: {error_detail}'
            raise httpx.HTTPStatusError(error_msg, request=e.request, response=e.response) from e

        yield Response(
            current_chunk=None,
            final_status=FinalStatus(
                content=total_content,
                reasoning=total_cot_content,
                tool_calls=tool_calls_snapshot(),
                finish_reason=finish_reason,
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
                cache_read_tokens=cache_read,
                prompt_cache_hit_tokens=prompt_cache_hit_tokens,
                prompt_cache_miss_tokens=prompt_cache_miss_tokens,
                total_tokens=total_tokens
            ),
            is_final=True
        )
