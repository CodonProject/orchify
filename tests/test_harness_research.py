import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify import Tool
from orchify.harness import (
    ProfileError,
    Provenance,
    Session,
    SessionError,
    WorkspaceArtifactStore,
)
from orchify.workspace import Workspace
from orchify.harness.profiles import research as research_module
from orchify.harness.profiles.research import (
    FetchedPage,
    HttpFetchProvider,
    ResearchCitationVerifier,
    ResearchError,
    ResearchProfile,
    SearchResult,
    validate_public_url,
)
from orchify.harness.task import TaskSpec
from orchify.harness.verifier import VerificationContext
from orchify.testing import FakeLLM, final, tool_call


class FakeSearch:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.queries = []

    def search(self, query, *, limit):
        self.queries.append((query, limit))
        return self.results[:limit]


class FakeFetch:
    def __init__(self, pages=None):
        self.pages = dict(pages or {})
        self.calls = []

    def fetch(self, url, *, timeout=None):
        self.calls.append((url, timeout))
        if url not in self.pages:
            raise ResearchError(f'missing fake page: {url}')
        return self.pages[url]


def _root(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    return root


def _tool_texts(calls):
    return [
        str(message.get('content') or '')
        for call in calls
        for message in call['messages']
        if message.get('role') == 'tool'
    ]


def test_research_profile_tools_policy_and_config(tmp_path):
    '''The research profile exposes a fixed, network-read tool set and extras are gated.'''
    root = _root(tmp_path)
    search = FakeSearch()
    fetch = FakeFetch()
    extra = Tool(func=lambda: 'extra-ok', name='extra', description='Extra tool')
    llm = FakeLLM([[final('ok')]])

    with Session(
        root,
        llm,
        profile='research',
        profile_config={'search_provider': search, 'fetch_provider': fetch},
        state_dir=tmp_path / 'state-profile',
        compaction=False,
        prompt_cache=False,
    ) as session:
        assert session.profile_name == 'research'
        assert set(session.tool_names) == {
            'search',
            'fetch_url',
            'read_source',
            'list_sources',
            'save_note',
            'save_report',
        }
        assert session.permission == 'research'
        assert 'run_command' not in session.tool_names

    with Session(
        root,
        llm,
        profile=ResearchProfile(search, fetch),
        state_dir=tmp_path / 'state-extra-allowed',
        extra_tools=[extra],
        allow_tools=['extra'],
        compaction=False,
        prompt_cache=False,
    ) as session:
        assert 'extra' in session.tool_names

    with Session(
        root,
        llm,
        profile=ResearchProfile(search, fetch),
        state_dir=tmp_path / 'state-extra-denied',
        extra_tools=[extra],
        compaction=False,
        prompt_cache=False,
    ) as session:
        assert 'extra' not in session.tool_names

    with pytest.raises(SessionError):
        Session(
            root,
            llm,
            profile=ResearchProfile(search, fetch),
            permission='read_only',
            state_dir=tmp_path / 'state-preset',
            compaction=False,
        )
    with pytest.raises(SessionError):
        Session(
            root,
            llm,
            profile='research',
            profile_config={},
            state_dir=tmp_path / 'state-missing-provider',
            compaction=False,
        )
    with pytest.raises(ProfileError):
        ResearchProfile(None)


def test_research_search_fetch_note_flow(tmp_path):
    '''Fake providers run end to end; fetched sources and notes become artifacts.'''
    root = _root(tmp_path)
    url = 'https://example.test/alpha'
    search = FakeSearch([
        SearchResult(
            title='Alpha paper',
            url=url,
            snippet='Alpha snippet',
            published='2026-01-02',
        )
    ])
    fetch = FakeFetch({
        url: FetchedPage(
            url=url,
            final_url=url,
            title='Alpha paper',
            text='Alpha evidence text.',
            content_type='text/plain',
            status=200,
            fetched_at=123.0,
        )
    })
    llm = FakeLLM([
        [final('', [tool_call('search', json.dumps({'query': 'alpha'}))])],
        [final('', [tool_call('fetch_url', json.dumps({'url': url}))])],
        [final('', [tool_call('save_note', json.dumps({
            'title': 'Alpha note',
            'content': 'Alpha says evidence exists.',
        }))])],
        [final('done')],
    ])
    profile = ResearchProfile(search, fetch, preview_chars=32, fetch_timeout=7.0)
    with Session(
        root,
        llm,
        profile=profile,
        state_dir=tmp_path / 'state-flow',
        compaction=False,
        prompt_cache=False,
    ) as session:
        result = session.ask('find alpha')
        assert result.answer == 'done'
        assert search.queries == [('alpha', 5)]
        assert fetch.calls == [(url, 7.0)]
        texts = _tool_texts(llm.calls)
        assert any('Alpha paper' in text for text in texts)
        assert any('Source saved: [src:' in text for text in texts)
        sources = session.artifacts.list('source')
        notes = session.artifacts.list('note')
        assert len(sources) == 1
        assert len(notes) == 1
        source = sources[0]
        assert source.provenance is not None
        assert source.provenance.url == url
        assert source.provenance.tool == 'fetch_url'
        assert source.provenance.content_digest == source.digest
        assert source.provenance.metadata['title'] == 'Alpha paper'
        assert session.artifacts.get(source).decode() == 'Alpha evidence text.'
        assert notes[0].provenance.metadata['title'] == 'Alpha note'
        assert session.artifacts.get(notes[0]).decode() == 'Alpha says evidence exists.'
        assert result.verification is not None
        assert result.verification.status == 'failed'
        checks = {check.name: check.status for check in result.verification.checks}
        assert checks['report_exists'] == 'failed'


def test_research_read_sources_and_report_verification(tmp_path):
    '''read_source/list_sources feed a citation check that can pass end to end.'''
    root = _root(tmp_path)
    workspace = Workspace(str(root))
    store = WorkspaceArtifactStore(workspace)
    source = store.put(
        'source',
        'Alpha evidence text.',
        provenance=Provenance(
            source='test',
            url='https://example.test/alpha',
            metadata={'title': 'Alpha'},
        ),
    )
    report = (
        '# Report\n\n## Summary\n'
        f'Alpha evidence is discussed here [src:{source.id}].\n'
    )
    llm = FakeLLM([
        [final('', [tool_call('read_source', json.dumps({
            'source_id': source.id, 'offset': 6, 'limit': 5,
        }))])],
        [final('', [tool_call('list_sources', '{}')])],
        [final('', [tool_call('save_report', json.dumps({
            'title': 'Alpha report', 'content': report,
        }))])],
        [final('done')],
    ])
    with Session(
        root,
        llm,
        profile='research',
        profile_config={
            'search_provider': FakeSearch(),
            'fetch_provider': FakeFetch(),
            'required_sections': ['Summary'],
        },
        state_dir=tmp_path / 'state-report',
        compaction=False,
        prompt_cache=False,
    ) as session:
        result = session.ask('write the alpha report')
        assert result.answer == 'done'
        texts = _tool_texts(llm.calls)
        assert any('evide' in text for text in texts)
        assert any(f'[src:{source.id}] Alpha' in text for text in texts)
        reports = session.artifacts.list('report')
        assert len(reports) == 1
        assert session.artifacts.get(reports[0]).decode() == report
        assert result.verification is not None
        assert result.verification.status == 'passed'
        assert result.verification.verifier == 'research-citations'
        assert 'human review' in result.verification.feedback.lower()
        check_names = {check.name for check in result.verification.checks}
        assert {
            'report_exists',
            'report_non_empty',
            'required_sections',
            'citations_present',
            'citation_ids_resolve',
            'source_metadata',
            'source_integrity',
        } <= check_names


def test_research_citation_verifier_failures(tmp_path):
    '''Missing reports, bad citations, missing metadata and missing sections fail closed.'''
    root = _root(tmp_path)
    workspace = Workspace(str(root))
    store = WorkspaceArtifactStore(workspace)
    context = VerificationContext(
        task=TaskSpec(goal='test citation rules'),
        workspace=workspace,
        artifacts=store,
    )
    verifier = ResearchCitationVerifier(
        min_citations=1,
        required_sections=('Summary', 'Sources'),
    )
    missing = verifier.verify(context)
    assert missing.status == 'failed'
    assert {check.name: check.status for check in missing.checks}['report_exists'] == 'failed'

    source = store.put(
        'source',
        'evidence',
        provenance=Provenance(
            source='test', url='https://example.test/source',
        ),
    )
    store.put(
        'report',
        '# Report\n\n## Summary\nNo citation.\n',
        provenance=Provenance(source='agent'),
    )
    uncited = verifier.verify(context)
    checks = {check.name: check.status for check in uncited.checks}
    assert uncited.status == 'failed'
    assert checks['citations_present'] == 'failed'
    assert checks['required_sections'] == 'failed'

    store.put(
        'report',
        '# Report\n\n## Summary\n[src:missing-id]\n\n## Sources\nUnknown.\n',
        provenance=Provenance(source='agent'),
    )
    unknown = verifier.verify(context)
    checks = {check.name: check.status for check in unknown.checks}
    assert unknown.status == 'failed'
    assert checks['citations_present'] == 'passed'
    assert checks['required_sections'] == 'passed'
    assert checks['citation_ids_resolve'] == 'failed'

    bad_source = store.put(
        'source',
        'no url provenance',
        provenance=Provenance(source='test'),
    )
    store.put(
        'report',
        '# Report\n\n## Summary\n'
        f'[src:{bad_source.id}]\n\n## Sources\nNo URL.\n',
        provenance=Provenance(source='agent'),
    )
    metadata_failure = verifier.verify(context)
    checks = {check.name: check.status for check in metadata_failure.checks}
    assert metadata_failure.status == 'failed'
    assert checks['citation_ids_resolve'] == 'passed'
    assert checks['source_metadata'] == 'failed'

    store.put(
        'report',
        '# Report\n\n## Summary\n'
        f'[src:{source.id}]\n\n## Sources\nOne source.\n',
        provenance=Provenance(source='agent'),
    )
    passed = verifier.verify(context)
    assert passed.status == 'passed'
    assert passed.evidence and passed.evidence[0].id == source.id


def test_validate_public_url_rejects_private_and_bad_urls():
    '''The built-in fetch guard rejects private destinations and non-http schemes.'''
    assert validate_public_url(
        'https://93.184.216.34/page', resolve_dns=False
    ) == 'https://93.184.216.34/page'
    assert validate_public_url(
        'https://example.test/page', resolve_dns=False
    ) == 'https://example.test/page'
    for bad in (
        'http://127.0.0.1/',
        'http://10.0.0.1/',
        'http://192.168.1.1/',
        'http://localhost/',
        'https://[::1]/',
        'file:///etc/passwd',
        'ftp://example.test/',
        'https://user:pass@example.test/',
    ):
        with pytest.raises(ResearchError):
            validate_public_url(bad, resolve_dns=False)


class _FakeHttpResponse:
    def __init__(self, status, headers, body=b''):
        self.status_code = status
        self.headers = dict(headers)
        self._body = body
        self.encoding = 'utf-8'
        self._chunks = [body] if body else []

    def iter_bytes(self):
        for chunk in self._chunks:
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeHttpClient:
    def __init__(self, response, kwargs):
        self.response = response
        self.kwargs = kwargs
        self.seen = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def stream(self, method, url):
        self.seen.append((method, url))
        return self.response


def test_http_fetch_provider_extracts_and_limits(monkeypatch):
    '''HTML is stripped to text, size is capped and redirects are revalidated.'''
    holders = []
    response = _FakeHttpResponse(
        200,
        {'content-type': 'text/html; charset=utf-8'},
        b'<html><head><title>Alpha Page</title></head>'
        b'<body><p>Hello world</p><script>bad()</script></body></html>',
    )

    def factory(**kwargs):
        client = _FakeHttpClient(response, kwargs)
        holders.append(client)
        return client

    monkeypatch.setattr(research_module.httpx, 'Client', factory)
    provider = HttpFetchProvider(timeout=2.5)
    page = provider.fetch('https://93.184.216.34/page')
    assert page.title == 'Alpha Page'
    assert 'Hello world' in page.text
    assert 'bad()' not in page.text
    assert page.content_type == 'text/html'
    assert holders and holders[0].seen == [
        ('GET', 'https://93.184.216.34/page')
    ]
    assert holders[0].kwargs['timeout'] == 2.5
    assert holders[0].kwargs['follow_redirects'] is False

    holders.clear()
    response = _FakeHttpResponse(
        200,
        {'content-type': 'text/plain'},
        b'0123456789',
    )
    oversized = HttpFetchProvider(max_bytes=5)
    with pytest.raises(ResearchError, match='exceeds'):
        oversized.fetch('https://93.184.216.34/page')
    with pytest.raises(ResearchError, match='exceeds'):
        HttpFetchProvider(max_bytes=3).fetch('https://93.184.216.34/page')

    response = _FakeHttpResponse(
        200, {'content-type': 'application/pdf'}, b'%PDF-1.4'
    )
    with pytest.raises(ResearchError, match='unsupported content type'):
        HttpFetchProvider().fetch('https://93.184.216.34/file.pdf')

    response = _FakeHttpResponse(
        302, {'location': 'http://127.0.0.1/private'}
    )
    with pytest.raises(ResearchError):
        HttpFetchProvider().fetch('https://93.184.216.34/start')

    with pytest.raises(ValueError):
        HttpFetchProvider(timeout=0)
    with pytest.raises(ValueError):
        HttpFetchProvider(max_bytes=0)
