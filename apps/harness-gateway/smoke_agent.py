"""Small opt-in live run in an empty temporary workspace. Uses the repository provider."""

import os, tempfile, time
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    os.environ["HARNESS_HOME"] = tmp
    os.environ["HARNESS_WORKSPACE"] = str(Path(tmp) / "work")
    import server as s

    (s.WORK / "sample.txt").write_text("A=18, B=24")
    cfg = dict(
        provider="env",
        model=s.get("providers", "env")["model"],
        thinking="disabled",
        effort="adaptive",
        tools=s.AGENT_TOOLS + ["read_file"],
        requests=12,
        cap=768,
        minutes=3,
        tokens=7200,
        window=32768,
        persistent="harness",
        toolLimit=14,
        interval=0,
        loading="full",
    )
    r = s.launch(
        s.config("sessions", {})["id"],
        "用 manage_work 创建一个任务。调用 spawn_agent 让临时审查员读取 sample.txt 计算 A+B，你也读取文件并核验。调用 present_file 交付原文件，完成工作清单并调用 stop_persistent，最终回答包含数值。",
        cfg,
        [],
        s.uid(),
    )
    while r["id"] in s.handles:
        time.sleep(0.25)
    tools = [e["text"] for e in r["events"] if e["type"] == "tool"]
    print(
        r["state"], r.get("error"), r["usage"], tools, "verified", "42" in r["answer"]
    )
    children = [x for x in s.items["runs"].values() if x.get("parent") == r["id"]]
    child_ok = any(
        "42" in x["answer"]
        and any(e["type"] == "tool" and e["text"] == "read_file" for e in x["events"])
        for x in children
    )
    file_ok = any(
        e["type"] == "artifact"
        and (s.HOME / "uploads" / e["file"]).read_bytes()
        == (s.WORK / "sample.txt").read_bytes()
        for e in r["events"]
    )
    print(
        "child verified",
        child_ok,
        "file verified",
        file_ok,
        "termination",
        r.get("completion"),
    )
    s.db.close()
    assert (
        r["state"] == "done"
        and "42" in r["answer"]
        and file_ok
        and child_ok
        and r.get("completion") == "stop_persistent"
        and set(s.AGENT_TOOLS) <= set(tools)
        and r.get("work")
        and all(x["state"] == "complete" for x in r["work"])
    )
