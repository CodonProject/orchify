"""Opt-in projection for full histories of a versioned JSON record tool."""
import json
import re


def project_records(messages, tool, mode='revision'):
    """Keep data in tool role. Requires a complete history, including earlier revisions.

    Tool payload: {"records":[{"key":"...", "rev":int, "value":int|null}], ...}.
    Null rev or missing rev means order unknown. Null value means revoked.
    A bad payload disables projection for the whole request.
    """
    if mode not in ('arrival', 'revision', 'query', 'multi'):
        raise ValueError('unknown record mode')
    ids = set()
    batches = []
    grouped = {}
    question = ''
    for i, message in enumerate(messages):
        role = message.get('role')
        if role == 'user' and isinstance(message.get('content'), str):
            question = message['content']
        if role == 'assistant':
            ids = {c['id'] for c in message.get('tool_calls') or []
                   if c.get('id') and c.get('function', {}).get('name') == tool}
        if role != 'tool' or message.get('tool_call_id') not in ids:
            continue
        source = message['tool_call_id']
        ids.remove(source)
        try:
            batch = json.loads(message['content'])
            if not isinstance(batch, dict) or not isinstance(batch.get('records'), list):
                raise ValueError
            for rec in batch['records']:
                if not isinstance(rec, dict) or set(rec) not in ({'key','value'}, {'key','value','rev'}):
                    raise ValueError
                key, rev, value = rec['key'], rec.get('rev'), rec['value']
                if not isinstance(key, str) or not re.fullmatch('[a-z][a-z0-9_]{0,63}', key):
                    raise ValueError
                if rev is not None and (type(rev) is not int or rev < 0):
                    raise ValueError
                if value is not None and type(value) is not int:
                    raise ValueError
                grouped.setdefault(key, []).append((rev, value, source))
        except (ValueError, TypeError, KeyError):
            return messages, 'invalid'
        batches.append((i, batch))
    if not batches or not grouped:
        return messages, 'absent'
    keys = set(grouped)
    if mode in ('query', 'multi'):
        # Only filter on an explicit key list; no guesses from free text.
        match = re.fullmatch(r'current\(([a-z][a-z0-9_]{0,63})\)', question.strip())
        if mode == 'multi':
            match = re.fullmatch(r'current\(([a-z][a-z0-9_]{0,63}(?:,[a-z][a-z0-9_]{0,63})*)\)', question.strip())
        if match:
            requested = set(match[1].split(','))
            if not requested <= keys:
                return messages, 'missing_key'
            keys = requested
    snapshot = {}
    for key in sorted(keys):
        rows = grouped[key]
        if mode == 'arrival':
            rows = rows[-1:]
        if any(r[0] is None for r in rows):
            snapshot[key] = {'state':'unknown'}
            continue
        rev = max(r[0] for r in rows)
        latest = [r for r in rows if r[0] == rev]
        if len({r[1] for r in latest}) > 1:
            snapshot[key] = {'state':'conflict','rev':rev}
            continue
        _, value, source = latest[-1]
        snapshot[key] = dict(state='revoked' if value is None else 'current',
                             rev=rev, value=value, source=source)
    output = list(messages)
    for i, batch in batches:
        if 'derived_snapshot' in batch:
            return messages, 'invalid'
        batch['records'] = []
        if i == batches[-1][0]:
            batch['derived_snapshot'] = snapshot
        output[i] = dict(messages[i], content=json.dumps(batch, separators=(',', ':')))
    return output, 'projected'
