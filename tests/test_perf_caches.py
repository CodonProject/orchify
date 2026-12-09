"""Caches and bounded work that keep the hot paths cheap."""

import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify import tokens
from orchify.llm.base import Chunk, Response
from orchify.llm.record import _decode, _encode
from orchify.multimodal import as_data_url
from orchify.store import SQLiteRunStore


def test_token_estimates_are_memoized_per_string(monkeypatch):
    '''The same content string is scanned once, not on every budget check.'''
    calls = []
    real = tokens.count_cjk

    def counted(text):
        calls.append(text)
        return real(text)

    tokens._count_tokens_cached.cache_clear()
    monkeypatch.setattr(tokens, 'count_cjk', counted)
    first = tokens.estimate_tokens('你好世界 你好世界')
    second = tokens.estimate_tokens('你好世界 你好世界')
    assert first == second
    assert len(calls) == 1


def test_serialized_cache_is_bounded():
    '''Re-measuring tool schemas never grows the memo without bound.'''
    for index in range(tokens._SERIALIZED_MAX + 40):
        tokens._serialize([{'index': index}])
    assert len(tokens._SERIALIZED) <= tokens._SERIALIZED_MAX
    tools = [{'type': 'function', 'function': {'name': 'echo'}}]
    assert tokens.estimate_tools(tools) == tokens.estimate_tools(tools)


def test_local_images_are_encoded_once(monkeypatch):
    '''The same file is read and base64-encoded once until it changes.'''
    import orchify.multimodal as multimodal

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.data',
                        'image-%s.png' % uuid.uuid4().hex[:8])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as handle:
        handle.write(b'\x89PNG\r\n\x1a\n' + b'x' * 16)
    calls = []
    real = multimodal.base64.b64encode

    def counted(data):
        calls.append(data)
        return real(data)

    multimodal._cached_path_data_url.cache_clear()
    monkeypatch.setattr(multimodal.base64, 'b64encode', counted)
    try:
        first = as_data_url(path)
        second = as_data_url(path)
        assert first == second
        assert first.startswith('data:image/png;base64,')
        assert len(calls) == 1
    finally:
        os.remove(path)


def test_recorded_tool_accumulation_is_deduplicated():
    '''Unchanged cumulative tool calls are stored once and replayed intact.'''
    total = [{'id': 'call-1', 'type': 'function',
              'function': {'name': 'echo', 'arguments': '{}'}}]
    first = _encode(Response(current_chunk=Chunk(is_cot=False, content='',
                                                total_tool_call=total),
                             final_status=None, is_final=False))
    second = _encode(Response(current_chunk=Chunk(is_cot=False, content='',
                                                 total_tool_call=[dict(total[0])]),
                              final_status=None, is_final=False),
                     previous_total=total)
    assert first['chunk']['total_tool_call'] == total
    assert second['chunk']['total_tool_call'] is None
    replayed = _decode(second, previous_total=total)
    assert replayed.current_chunk.total_tool_call == total


def test_sqlite_store_waits_on_locks():
    '''The SQLite store sets a busy timeout instead of failing immediately.'''
    directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.data',
                             'sqlite-%s' % uuid.uuid4().hex[:8])
    store = SQLiteRunStore(os.path.join(directory, 'runs.db'))
    try:
        from sqlite3 import Connection
        assert isinstance(store._conn, Connection)
        assert store._conn.execute('PRAGMA busy_timeout').fetchone()[0] == 30000
    finally:
        store.close()
        import shutil
        shutil.rmtree(directory, ignore_errors=True)
