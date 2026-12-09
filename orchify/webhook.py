"""Outbound webhook delivery for terminal run events.

Set ``ORCHIFY_WEBHOOK_URL`` (and optionally ``ORCHIFY_WEBHOOK_SECRET``) on the
API server to receive one JSON ``POST`` per finished (``run:finish``) or
aborted (``agent:abort``) run. Delivery is best-effort: failures are logged at
debug level and never affect the run itself.
"""
from typing import Any, Dict
import time
import uuid

from orchify.backend import orchify_web_backend
from orchify.utils import get_logger


logger = get_logger(__name__)


class Webhook:
    '''One outbound endpoint for terminal run events.'''

    def __init__(self, url: str = '', secret: str = '') -> None:
        '''Create a disabled webhook until ``url`` is set.

        Args:
            url (str): Destination URL; empty disables delivery.
            secret (str): Optional shared secret sent as ``X-Webhook-Secret``.
        '''
        self.url = url
        self.secret = secret

    async def dispatch(self, event: Dict[str, Any]) -> bool:
        '''POST one run event to the configured endpoint.

        Args:
            event (Dict[str, Any]): The serialized run event.

        Returns:
            bool: True when the endpoint accepted the delivery.
        '''
        if not self.url:
            return False
        inner: Dict[str, Any] = event['event'] if isinstance(event.get('event'), dict) else {}
        payload = {
            'id': uuid.uuid4().hex,
            'type': event.get('type') or event.get('event_type') or inner.get('type') or '',
            'run_id': event.get('run_id') or inner.get('run_id') or '',
            'status': event.get('status', ''),
            'timestamp': time.time(),
            'data': event.get('data') if isinstance(event.get('data'), dict) else event,
        }
        headers = {'Content-Type': 'application/json'}
        if self.secret:
            headers['X-Webhook-Secret'] = self.secret
        try:
            await self.post_json(self.url, headers, payload)
        except Exception as exc:
            logger.debug('[Webhook] delivery failed: %s', exc)
            return False
        return True

    async def post_json(self, url: str, headers: Dict[str, str],
                        payload: Dict[str, Any]) -> Any:
        '''Deliver one payload; separated so tests can intercept it.'''
        return await orchify_web_backend.post_json_async(url, headers, payload)


#: Process-wide webhook; configure ``url``/``secret`` (the server reads them
#: from ``ORCHIFY_WEBHOOK_URL``/``ORCHIFY_WEBHOOK_SECRET``).
orchify_webhook = Webhook()
