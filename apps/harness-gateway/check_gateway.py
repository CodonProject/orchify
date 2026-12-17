import os, tempfile, time
from pathlib import Path

tmp = tempfile.TemporaryDirectory()
os.environ["HARNESS_HOME"] = tmp.name
os.environ["HARNESS_WORKSPACE"] = tmp.name + "/work"
os.environ["HARNESS_DOTENV"] = tmp.name + "/missing.env"
import server as s
import atexit

atexit.register(s.db.close)
original = s.adapter
from orchify.testing import FakeLLM, final, tool_call

c = dict(
    provider="test",
    model="mock",
    thinking="auto",
    effort="low",
    tools=["read_file"],
    requests=5,
    cap=512,
    minutes=1,
    tokens=2500,
    window=8192,
    persistent="off",
    toolLimit=4,
)
s.items["providers"]["test"] = dict(
    id="test",
    name="测试模型",
    protocol="chat",
    base="http://127.0.0.1:8080/v1",
    models=["mock"],
    model="mock",
    vision=True,
    tools=True,
    mode="switch",
    levels=[],
    native=False,
)


def test_real():
    (s.WORK / "test.txt").write_text("ok")
    model = FakeLLM(
        [[final("", [tool_call("read_file", '{"path":"test.txt"}')])], [final("ok")]]
    )
    s.adapter = lambda *_: model
    sid = s.config("sessions", {})["id"]
    r = s.launch(sid, "read", c, [], s.uid())
    for _ in range(100):
        if r["state"] not in s.active:
            break
        time.sleep(0.05)
    print(r["state"], r.get("error"), r["events"], len(model.calls))
    assert r["answer"] == "ok" and any(e["type"] == "result" for e in r["events"])


def wait(r, state=None):
    for _ in range(160):
        if r["state"] == state if state else r["state"] not in s.active:
            return
        time.sleep(0.05)
    raise AssertionError((r["state"], r.get("error"), r["events"]))


def test_approval():
    for yes in [False, True]:
        model = FakeLLM(
            [
                [
                    final(
                        "",
                        [
                            tool_call(
                                "write_file", '{"path":"out.txt","content":"good"}'
                            )
                        ],
                    )
                ],
                [final("finished")],
            ]
        )
        s.adapter = lambda *_: model
        sid = s.config("sessions", {})["id"]
        r = s.launch(sid, "write", dict(c, tools=["write_file"]), [], s.uid())
        wait(r, "approval")
        assert not (s.WORK / "out.txt").exists()
        s.control(r["id"], "approval", dict(id=r["approval"]["id"], reply=yes))
        wait(r)
        assert (s.WORK / "out.txt").exists() == yes and r["state"] == "done"
        if yes:
            assert any(e["type"] == "diff" for e in r["events"])


def test_persistent():
    model = FakeLLM([[final("checkpoint [CONTINUE]")], [final("completed [DONE]")]])
    s.adapter = lambda *_: model
    sid = s.config("sessions", {})["id"]
    r = s.launch(sid, "long", dict(c, persistent="harness", interval=1), [], s.uid())
    wait(r, "waiting")
    s.control(r["id"], "pause", {})
    wait(r, "paused")
    s.control(r["id"], "resume", {})
    wait(r)
    assert r["state"] == "done" and r["answer"] == "completed" and len(model.calls) == 2
    assert any(e["type"] == "checkpoint" for e in r["events"])


def test_tool_calls_are_unlimited(monkeypatch):
    reads = [tool_call("read_file", '{"path":"test.txt"}')] * 8
    model = FakeLLM(
        [
            [final("", reads)],
            [final("finished [DONE]")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    (s.WORK / "test.txt").write_text("ok")
    r = s.launch(
        s.config("sessions", {})["id"],
        "quota",
        dict(
            c,
            persistent="harness",
            interval=0,
            toolLimit=4,
            requests=10,
            tokens=12000,
            tools=["read_file"],
        ),
        [],
        s.uid(),
    )
    wait(r)
    assert r["state"] == "done" and r["answer"] == "finished", (
        r["state"],
        r.get("error"),
        r["events"],
    )
    results = [e for e in r["events"] if e["type"] == "result"]
    assert len(results) == 8 and r["usage"]["tools"] == 8


def test_vision():
    model = FakeLLM([[final("image")]])
    s.adapter = lambda *_: model
    sid = s.config("sessions", {})["id"]
    key = s.uid()
    s.save("files", dict(id=key, name="image.png", mime="image/png"))
    (s.HOME / "uploads" / key).write_bytes(b"test")
    r = s.launch(sid, "describe", c, [key], s.uid())
    wait(r)
    assert "data:image/png;base64" in str(model.calls)
    assert r["answer"] == "image"


def test_adapter():
    for mode in ("none", "levels", "switch"):
        llm = original(
            dict(
                s.items["providers"]["test"], base="http://127.0.0.1:8080/v1", mode=mode
            ),
            {},
        )
        data = llm._build_payload(
            [], "mock", None, 0, 1, False, 512, "enabled", "high", {}
        )
        assert "thinking" not in data
        assert ("enable_thinking" in data) == (mode == "switch")
        assert ("reasoning_effort" in data) == (mode == "levels")


def test_child(monkeypatch):
    parent_model = FakeLLM([[{"delay": 0.2}, final("parent result")]])
    child_model = FakeLLM([[final("child result")]])
    monkeypatch.setattr(
        s,
        "adapter",
        lambda p, r: child_model if r.get("parent") else parent_model,
    )
    parent = s.launch(
        s.config("sessions", {})["id"],
        "parent",
        dict(c, level="medium"),
        [],
        s.uid(),
    )
    agent = s.config(
        "agents",
        dict(
            name="tester",
            prompt="inspect",
            config=dict(c, tools=["read_file", "write_file"]),
        ),
    )
    child = s.launch_child(parent, "child", agent["id"])
    wait(child)
    wait(parent)
    assert child["config"]["tools"] == ["read_file"]
    assert child["answer"] == "child result"
    assert parent["answer"] == "parent result"
    assert parent["usage"]["requests"] == 2 and parent["held"] == 0


def test_replay(monkeypatch):
    monkeypatch.setattr(
        s,
        "adapter",
        lambda *_: FakeLLM([[{"delay": 0.5}, final("ok")]]),
    )
    sid = s.config("sessions", {})["id"]
    k = s.uid()
    r = s.launch(
        sid,
        "parent",
        dict(c, level="medium"),
        [],
        k,
    )
    assert r is s.launch(sid, "parent", c, [], k)
    try:
        s.launch(sid, "again", c, [], s.uid())
    except s.HTTPException as e:
        assert e.status_code == 409
    else:
        raise AssertionError()
    s.control(k, "stop", {})
    wait(r)
    assert r["state"] == "stopped"


def test_native(monkeypatch):
    import asyncio, httpx, json

    sent = []

    async def mock(request):
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "id": "resp_local",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
            },
        )

    original_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: original_client(transport=httpx.MockTransport(mock), **kwargs),
    )
    r = dict(id=s.uid(), config={"persistent": "native"}, events=[])
    llm = s.Responses(
        dict(base="https://example.org/v1", protocol="responses", id="stub"), r
    )

    async def collect():
        return [
            x
            async for x in llm._core_request(
                messages=[dict(role="user", content="task")],
                model="model",
                max_tokens=500,
                thinking="enabled",
                effort="high",
            )
        ]

    result = asyncio.run(collect())
    assert result[-1].final_status.content == "ok"
    assert sent[0]["reasoning"] == {"experimental": {"persistent": {"deadline": "24h"}}}
    assert sent[0]["background"] and {"type": "clock"} in sent[0]["tools"]
    s.remove("runs", r["id"])


def test_local_api():
    from fastapi.testclient import TestClient

    with TestClient(s.app, base_url="http://127.0.0.1") as client:
        assert client.post("/api/config/sessions", json={}).status_code == 403
        assert (
            client.get(
                "/api/state", headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )
        data = client.get("/api/state").json()
        assert not any("key" in p for p in data["providers"])
        assert client.post(
            "/api/config/sessions", json={}, headers={"X-Orchify": "web"}
        ).is_success


def test_deny_commit_marker():
    model = FakeLLM([[final("not complete [DONE]")], [final("PASS [DONE]")]])
    s.adapter = lambda *_: model
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid,
        "long",
        dict(c, persistent="harness", interval=0, accept="PASS"),
        [],
        s.uid(),
    )
    wait(r)
    assert r["state"] == "done" and len(model.calls) == 2 and "PASS" in r["answer"]


def test_auto_rules():
    safe = dict(commandPolicy="safe")
    cmd = "dir" if os.name == "nt" else "pwd"
    assert s.allow_command(safe, cmd)
    assert not s.allow_command({}, cmd)
    assert not s.allow_command(safe, cmd + " & echo hello")
    assert s.allow_command(dict(commandPolicy="all"), "echo test")


def test_compact_unlimited(monkeypatch):
    model = FakeLLM([[final("recap")], [final("ok")]])
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    sid = s.config("sessions", {})["id"]
    context = [
        dict(role=role, content="previous text " * 200)
        for _ in range(10)
        for role in ("user", "assistant")
    ]
    r = s.launch(
        sid,
        "answer",
        dict(c, unlimited=True, requests=1, window=8192, tools=[]),
        [],
        s.uid(),
        context=context,
    )
    wait(r)
    assert (r["state"], r["answer"], r["usage"]["requests"], r["deadline"]) == (
        "done",
        "ok",
        2,
        None,
    ), str(r["events"])[-600:]


def test_command_in_session(monkeypatch):
    command = "dir /b" if os.name == "nt" else "pwd"
    model = FakeLLM(
        [
            [final("", [tool_call("run_command", s.json.dumps({"command": command}))])],
            [final("ok")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid, "list", dict(c, commandPolicy="safe", tools=["run_command"]), [], s.uid()
    )
    wait(r)
    assert r["state"] == "done" and r["usage"]["tools"] == 1, r["events"]


def test_search_and_read_without_prompt(monkeypatch):
    import socket, contextlib

    monkeypatch.setattr(
        socket, "getaddrinfo", lambda *_: [(0, 0, 0, 0, ("8.8.8.8", 443))]
    )

    @contextlib.contextmanager
    def fake_get(method, url, **kw):
        yield s.httpx.Response(
            200, text="<p>orchify fixture</p>", request=s.httpx.Request(method, url)
        )

    monkeypatch.setattr(s.httpx, "stream", fake_get)
    model = FakeLLM(
        [
            [final("", [tool_call("web_search", '{"query":"test"}')])],
            [final("", [tool_call("web_read", '{"url":"https://example.org"}')])],
            [final("ok")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid,
        "lookup",
        dict(c, tokens=5000, commandPolicy="ask", tools=["web_search", "web_read"]),
        [],
        s.uid(),
    )
    wait(r)
    assert [e["text"] for e in r["events"] if e["type"] == "result"] == [
        "orchify fixture"
    ] * 2, r["events"]


def test_full_write(monkeypatch):
    model = FakeLLM(
        [
            [
                final(
                    "",
                    [
                        tool_call(
                            "write_file", '{"path":"approved.txt","content":"yes"}'
                        )
                    ],
                )
            ],
            [final("ok")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid, "write", dict(c, commandPolicy="full", tools=["write_file"]), [], s.uid()
    )
    wait(r)
    assert (s.WORK / "approved.txt").read_text() == "yes", r["events"]


def test_persistent_autonomy(monkeypatch):
    def call(name, **kwargs):
        return [final("", [tool_call(name, s.json.dumps(kwargs))])]

    model = FakeLLM(
        [
            call("write_file", path="auto.txt", content="done"),
            call("ask_human", question="shall I continue?"),
            call("spawn_agent", role="helper", task="inspect"),
            [final("finished [DONE]")],
        ]
    )
    monkeypatch.setattr(
        s,
        "adapter",
        lambda p, r: FakeLLM([[final("child ok")]]) if r.get("parent") else model,
    )
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid,
        "autonomous",
        dict(
            c,
            persistent="harness",
            interval=0,
            commandPolicy="ask",
            tools=["read_file", "write_file", "ask_human", "spawn_agent"],
            requests=10,
            tokens=12000,
            toolLimit=10,
        ),
        [],
        s.uid(),
    )
    wait(r)
    assert r["state"] == "done" and r["answer"] == "finished", (
        r["state"],
        r.get("error"),
        r["events"],
    )
    assert (s.WORK / "auto.txt").read_text() == "done"
    assert any(
        e["type"] == "approval" and "持续运行自动放行" in e["text"] for e in r["events"]
    )
    assert any(
        e["type"] == "result" and "operator is not available" in e["text"]
        for e in r["events"]
    )
    child = next(x for x in s.items["runs"].values() if x["parent"] == r["id"])
    assert child["config"].get("autoApprove") is True
    assert child["answer"] == "child ok", child["events"]


def test_persistent_compaction(monkeypatch):
    (s.WORK / "big.txt").write_text("data " * 8000)
    model = FakeLLM(
        [
            [final("", [tool_call("read_file", '{"path":"big.txt"}')])],
            [final("round one")],
            [final("finished [DONE]")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid,
        "long persistent",
        dict(
            c,
            persistent="harness",
            interval=0,
            tools=["read_file"],
            requests=5,
            tokens=12000,
            window=4096,
            cap=128,
            toolLimit=4,
        ),
        [],
        s.uid(),
    )
    wait(r)
    assert r["state"] == "done" and r["answer"] == "finished", (
        r["state"],
        r.get("error"),
        r["events"],
    )


def test_autonomous_delivery(monkeypatch):
    (s.WORK / "report.md").write_text("result")

    def call(name, **kwargs):
        return [final("", [tool_call(name, s.json.dumps(kwargs))])]

    model = FakeLLM(
        [
            call("manage_work", action="create", kind="goal", title="verify"),
            call(
                "manage_work",
                action="create",
                kind="task",
                title="review",
                parent_id="1",
            ),
            call(
                "manage_work",
                action="create",
                kind="step",
                title="inspect",
                parent_id="2",
            ),
            call("stop_persistent", answer="premature"),
            call("spawn_agent", role="reviewer", task="check report"),
            *[
                call(
                    "manage_work",
                    action="complete",
                    item_id=str(i),
                    evidence="verified",
                )
                for i in (3, 2, 1)
            ],
            call("present_file", path="report.md"),
            call("stop_persistent", answer="report delivered"),
        ]
    )
    monkeypatch.setattr(
        s,
        "adapter",
        lambda p, r: FakeLLM([[final("child checked")]]) if r.get("parent") else model,
    )
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid,
        "review",
        dict(
            c,
            tools=s.AGENT_TOOLS + ["read_file"],
            requests=20,
            tokens=16000,
            toolLimit=20,
            window=32768,
            persistent="harness",
            interval=0,
        ),
        [],
        s.uid(),
    )
    wait(r)
    assert r["answer"] == "report delivered", (
        r["state"],
        r.get("error"),
        r["events"][-6:],
    )
    assert all(x["state"] == "complete" for x in r["work"])
    assert any(
        e["type"] == "result" and "child checked" in e["text"] for e in r["events"]
    )
    key = next(e["file"] for e in r["events"] if e["type"] == "artifact")
    assert (s.HOME / "uploads" / key).read_text() == "result"


def test_delegate_selection(monkeypatch):
    model = FakeLLM([[final("ok")]])
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid, "delegate off", dict(c, tools=["read_file", "delegate"]), [], s.uid()
    )
    wait(r)
    assert r["state"] == "done" and r["answer"] == "ok", r["events"]
    try:
        s.launch(
            sid,
            "delegate on",
            dict(c, tools=["read_file", "delegate"], delegate="missing"),
            [],
            s.uid(),
        )
    except s.HTTPException as e:
        assert e.status_code == 400 and "委派角色" in e.detail
    else:
        raise AssertionError("missing delegate should fail validation")


def test_explore(monkeypatch):
    model = FakeLLM([[final("initial finding")], [final("verified [DONE]")]])
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    r = s.launch(
        s.config("sessions", {})["id"],
        "verify",
        dict(c, persistent="harness", interval=0),
        [],
        s.uid(),
    )
    wait(r)
    assert r["answer"] == "verified" and r["usage"]["requests"] == 2


def test_thinking_capture(monkeypatch):
    model = FakeLLM(
        [
            [
                {
                    "final": {
                        "content": "",
                        "reasoning": "先读文件",
                        "tool_calls": [tool_call("read_file", '{"path":"test.txt"}')],
                    }
                }
            ],
            [{"final": {"content": "ok", "reasoning": "再总结", "tool_calls": []}}],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    (s.WORK / "test.txt").write_text("ok")
    r = s.launch(
        s.config("sessions", {})["id"],
        "think",
        dict(c, tools=["read_file"]),
        [],
        s.uid(),
    )
    wait(r)
    assert r["answer"] == "ok", r["events"]
    assert r["thinking"] == "先读文件\n\n再总结"
    tool = next(e for e in r["events"] if e["type"] == "tool")
    assert tool["params"] == '{"path": "test.txt"}'


def test_thinking_stream(monkeypatch):
    from orchify.llm.base import Chunk, FinalStatus, Response

    class StreamLLM(FakeLLM):
        async def _core_request(self, messages=None, model=None, tools=None, **kwargs):
            self.calls.append({"messages": messages or [], "model": model})
            yield Response(
                current_chunk=Chunk(
                    is_cot=True, content="先查", total_cot_content="先查"
                )
            )
            yield Response(
                current_chunk=Chunk(
                    is_cot=True, content="再答", total_cot_content="先查再答"
                )
            )
            yield Response(
                current_chunk=None,
                final_status=FinalStatus(
                    content="好", reasoning="先查再答", finish_reason="stop"
                ),
                is_final=True,
            )

    monkeypatch.setattr(s, "adapter", lambda *_: StreamLLM())
    r = s.launch(
        s.config("sessions", {})["id"],
        "stream thought",
        dict(c, tools=["read_file"]),
        [],
        s.uid(),
    )
    wait(r)
    assert r["answer"] == "好" and r["thinking"] == "先查再答", r["events"]


def test_workspaces_and_details(monkeypatch, tmp_path):
    model = FakeLLM(
        [
            [final("", [tool_call("read_file", '{"path":"note.txt"}')])],
            [final("ok [DONE]")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    project = tmp_path / "project-one"
    w = s.config("workspaces", {"name": "项目一", "path": str(project), "create": True})
    assert project.is_dir() and w["path"] == str(project.resolve())
    assert any(x["id"] == w["id"] for x in s.workspace_list())
    try:
        s.config("workspaces", {"name": "重复", "path": str(project)})
    except s.HTTPException as e:
        assert e.status_code == 400 and "已存在" in e.detail
    else:
        raise AssertionError("duplicate workspace accepted")
    try:
        s.config(
            "workspaces", {"name": "数据", "path": str(s.HOME / "data"), "create": True}
        )
    except s.HTTPException as e:
        assert e.status_code == 400 and "应用数据" in e.detail
    else:
        raise AssertionError("app data directory accepted")
    (project / "note.txt").write_text("hello")
    sid = s.config("sessions", {})["id"]
    r = s.launch(
        sid,
        "details",
        dict(
            c, persistent="harness", interval=0, workspace=w["id"], tools=["read_file"]
        ),
        [],
        s.uid(),
    )
    wait(r)
    assert r["state"] == "done" and r["answer"] == "ok", (
        r["state"],
        r.get("error"),
        r["events"],
    )
    assert r["workspace"] == {
        "id": w["id"],
        "name": "项目一",
        "path": str(project.resolve()),
    }
    req = next(e for e in r["events"] if e["type"] == "request")
    assert req["model"] == "mock" and req["max_tokens"] == 512
    assert req["messages"] >= 1 and req["tool_count"] >= 1
    assert req["input"] >= 0 and req["output"] >= 0 and "ms" in req
    result = next(e for e in r["events"] if e["type"] == "result")
    assert result["size"] >= len("hello") and "ms" in result
    assert r["stop_reason"] == "answer"
    try:
        s.launch(sid, "bad", dict(c, workspace="missing"), [], s.uid())
    except s.HTTPException as e:
        assert "工作区不存在" in e.detail
    else:
        raise AssertionError("missing workspace accepted")
    s.delete("workspaces", w["id"])
    assert all(x["id"] != w["id"] for x in s.workspace_list())
    assert s.get("sessions", sid).get("config", {}).get("workspace") == "default"


def test_environment(tmp_path, monkeypatch):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-b", "main")
    (tmp_path / "notes.md").write_text("first\n")
    git("add", "notes.md")
    (tmp_path / "untracked.txt").write_text("other")
    monkeypatch.setattr(s, "WORK", tmp_path)
    result = s.environment("default")
    assert (
        result["branch"],
        result["changed"],
        result["added"],
        result["untracked"],
    ) == ("main", 2, 1, 1)
    assert "query" not in result


def test_respect_approval_while_running(monkeypatch):
    model = FakeLLM(
        [
            [
                final(
                    "",
                    [
                        tool_call(
                            "write_file",
                            '{"path":"requires-approval.txt","content":"test"}',
                        )
                    ],
                )
            ],
            [final("blocked [BLOCKED]")],
        ]
    )
    monkeypatch.setattr(s, "adapter", lambda *_: model)
    r = s.launch(
        s.config("sessions", {})["id"],
        "write",
        dict(c, tools=["write_file"], persistent="harness", respectApproval=True),
        [],
        s.uid(),
    )
    wait(r, "approval")
    assert not (s.WORK / "requires-approval.txt").exists()
    s.control(r["id"], "stop", {})
    wait(r)
    assert r["state"] == "stopped"
