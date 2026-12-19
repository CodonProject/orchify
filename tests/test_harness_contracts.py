import hashlib
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchify import Tool
from orchify.harness import (
    ArtifactError,
    ArtifactStore,
    CheckResult,
    ContextPolicy,
    PermissionPolicy,
    PermissionRule,
    ProfileError,
    ProfileBundle,
    Provenance,
    RuntimeServices,
    Session,
    SessionError,
    TaskSpec,
    ToolPack,
    ToolSpec,
    VerificationResult,
    WorkspaceArtifactStore,
    resolve_profile,
)
from orchify.workspace import Workspace
from orchify.harness.toolspec import ResourceBinding
from orchify.testing import FakeLLM, final, tool_call


def _root(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    return root


def _session(tmp_path, llm, **kwargs):
    defaults = {
        'state_dir': tmp_path / 'state',
        'compaction': False,
        'prompt_cache': False,
    }
    defaults.update(kwargs)
    return Session(tmp_path / 'repo', llm, **defaults)


def test_workspace_artifact_store_roundtrip_and_provenance(tmp_path):
    root = _root(tmp_path)
    workspace = Workspace(str(root))
    store = WorkspaceArtifactStore(workspace)
    provenance = Provenance(
        source='unit-test',
        tool='save_note',
        url='https://example.test/note',
    )
    ref = store.put('note', 'hello', name='note.md', provenance=provenance)

    assert ref.kind == 'note'
    assert ref.name == 'note.md'
    assert ref.digest == hashlib.sha256(b'hello').hexdigest()
    assert store.get(ref) == b'hello'
    assert [item.id for item in store.list()] == [ref.id]
    assert store.list('other') == []
    assert store.list()[0].provenance.url == 'https://example.test/note'

    with pytest.raises(ValueError):
        store.put('bad kind', b'x')
    (workspace.root / ref.uri).write_text('tampered', encoding='utf-8')
    with pytest.raises(ArtifactError):
        store.get(ref)


def test_task_spec_merges_pressure_and_keeps_goal_compatibility():
    task = TaskSpec(
        goal='write a report',
        deliverable='report.md',
        constraints=('no network',),
        acceptance=('sources are cited',),
        pressure={'autonomy': 'high'},
        metadata={'id': 7},
    )
    merged = task.merged_pressure({
        'verification': 'strong',
        'autonomy': 'low',
        'environment': 'observable',
    })
    assert merged.pressure['autonomy'] == 'high'
    assert merged.pressure['verification'] == 'strong'
    assert 'Task goal: write a report' in merged.pin_text()
    assert 'Deliverable: report.md' in merged.pin_text()
    assert '- no network' in merged.pin_text()
    assert TaskSpec.from_prompt('say hi').pin_text() == 'say hi'
    with pytest.raises(ValueError):
        TaskSpec(goal='  ')


def test_permission_policy_uses_declared_tool_resources(tmp_path):
    root = _root(tmp_path)
    workspace = Workspace(str(root))
    tool = Tool(
        lambda target: target,
        name='inspect',
        description='Inspect a path.',
        parameters_schema={
            'type': 'object',
            'properties': {'target': {'type': 'string'}},
            'required': ['target'],
        },
        cache=False,
    )
    spec = ToolSpec(
        tool,
        effects=('read',),
        resources=(ResourceBinding('target', 'path', required=True),),
    )
    policy = PermissionPolicy(
        workspace,
        [PermissionRule(['inspect'], 'allow', paths=['allowed/**'])],
        default='deny',
        tool_specs={'inspect': spec},
    )
    assert policy.decide('inspect', {'target': 'allowed/a.txt'}).allowed
    assert policy.decide('inspect', {'target': 'other/b.txt'}).denied
    assert policy.decide('inspect', {'target': '../outside.txt'}).denied
    assert policy.decide('other_tool', {}).denied


class _FakeProfile:
    name = 'fake'
    version = '7'

    def bundle(self, services: RuntimeServices) -> ProfileBundle:
        artifacts = WorkspaceArtifactStore(services.workspace)

        def save_note(text: str) -> str:
            ref = artifacts.put(
                'note',
                text,
                name='note.md',
                provenance=Provenance(source='unit-test', tool='save_note'),
            )
            return ref.id

        tool = Tool(
            save_note,
            name='save_note',
            description='Persist one note artifact.',
            parameters_schema={
                'type': 'object',
                'properties': {'text': {'type': 'string'}},
                'required': ['text'],
            },
            cache=False,
        )
        specs = {'save_note': ToolSpec(tool, effects=('write',))}
        policy = PermissionPolicy(
            services.workspace,
            [PermissionRule(['save_note'], 'allow')],
            default='deny',
            tool_specs=specs,
        )

        class NoteVerifier:
            name = 'artifact-check'

            def verify(self, context):
                refs = context.artifacts.list('note')
                if not refs:
                    return VerificationResult.failed(feedback='no note artifact')
                content = context.artifacts.get(refs[0]).decode('utf-8')
                check = CheckResult(
                    'note_exists', 'passed', detail=content, data={'id': refs[0].id}
                )
                return VerificationResult.passed((check,), verifier=self.name)

        return ProfileBundle(
            tools=ToolPack({'save_note': tool}, specs),
            prompt='Fake profile prompt.',
            permissions=policy,
            permission_pin='Fake profile permission policy.',
            permission='custom',
            context=ContextPolicy(max_prompt_tokens=100000),
            artifacts=artifacts,
            verifier=NoteVerifier(),
            default_pressure={'verification': 'strong'},
            metadata={'profile': self.name, 'version': self.version},
        )


def test_fake_profile_task_tool_verifier_artifact_loop(tmp_path):
    root = _root(tmp_path)
    llm = FakeLLM([
        [final('', [tool_call('save_note', '{"text": "hello"}')])],
        [final('saved')],
    ])
    task = TaskSpec(
        goal='store a note',
        deliverable='note.md',
        acceptance=('note artifact exists',),
        pressure={'autonomy': 'high'},
    )
    with _session(
        tmp_path,
        llm,
        profile=_FakeProfile(),
        session_id='fake-profile',
    ) as session:
        result = session.ask(task)
        assert result.answer == 'saved'
        assert result.status == 'ok'
        assert result.profile == 'fake'
        assert result.profile_version == '7'
        assert result.task is not None
        assert result.task.pressure == {
            'verification': 'strong',
            'autonomy': 'high',
        }
        assert result.verification is not None
        assert result.verification.status == 'passed'
        assert result.verification.checks[0].name == 'note_exists'
        assert result.as_dict()['verification']['status'] == 'passed'
        assert session.permission == 'custom'
        assert session.tool_names == ['save_note']
        stored = session.artifacts.list('note')
        assert len(stored) == 1
        assert session.artifacts.get(stored[0]) == b'hello'

        record = session.eval_record()
        assert record.profile == 'fake'
        assert record.profile_version == '7'
        assert record.model == session.model
        assert record.stop_reason == 'answer'
        assert record.status == 'ok'
        assert record.task['goal'] == 'store a note'
        assert record.verification['status'] == 'passed'
        assert record.artifact_count == 1
        assert record.provenance_complete is True
        assert record.metadata['tools_visible'] == 1
        assert record.tools[0]['name'] == 'save_note'
        assert record.tools[0]['effects'] == ['write']
        assert record.permissions['mode'] == 'custom'


def test_fake_profile_verification_failure_is_not_hidden(tmp_path):
    _root(tmp_path)
    llm = FakeLLM([[final('no tool call')]])
    with _session(
        tmp_path,
        llm,
        profile=_FakeProfile(),
        session_id='fake-failure',
    ) as session:
        result = session.ask('store a note')
        assert result.status == 'ok'
        assert result.verification is not None
        assert result.verification.status == 'failed'
        assert result.verification.feedback == 'no note artifact'
        record = session.eval_record()
        assert record.verification['status'] == 'failed'
        assert record.artifact_count == 0


def test_session_no_verifier_reports_unverified_and_bad_profile(tmp_path):
    _root(tmp_path)
    llm = FakeLLM([[final('hello')]])
    with _session(tmp_path, llm, session_id='coding-default') as session:
        assert session.profile_name == 'coding'
        assert session.profile_version == '1'
        result = session.ask('say hello')
        assert result.verification is not None
        assert result.verification.status == 'unverified'
        assert 'no verifier' in result.verification.feedback
        assert session.eval_record().verification['status'] == 'unverified'

    with _session(tmp_path, llm, session_id='before-ask') as session:
        with pytest.raises(SessionError):
            session.eval_record()

    with pytest.raises(SessionError):
        _session(tmp_path, llm, session_id='bad-profile', profile='does-not-exist')
    with pytest.raises(SessionError):
        _session(tmp_path, llm, session_id='bad-config', profile='coding',
                 profile_config={'unexpected': True})


def test_resolve_profile_accepts_explicit_profile_object():
    profile = _FakeProfile()
    assert resolve_profile(profile) is profile
    assert resolve_profile('coding').name == 'coding'
    with pytest.raises(ProfileError):
        resolve_profile('unknown')
