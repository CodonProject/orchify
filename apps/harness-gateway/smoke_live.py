"""Optional single-turn paid smoke test. No tools or workspace content."""

import os, tempfile, time
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    os.environ["HARNESS_HOME"] = tmp
    os.environ["HARNESS_WORKSPACE"] = str(Path(tmp) / "space")
    import server as s

    cfg = dict(
        provider="env",
        model=s.get("providers", "env")["model"],
        thinking="disabled",
        effort="off",
        tools=[],
        requests=1,
        cap=128,
        minutes=1,
        tokens=128,
        window=8192,
        persistent="off",
        toolLimit=1,
    )
    r = s.launch(
        s.config("sessions", {})["id"],
        "Reply with only the word READY.",
        cfg,
        [],
        s.uid(),
    )
    for _ in range(360):
        if r["id"] not in s.handles:
            break
        time.sleep(0.2)
    print(
        r["state"],
        r.get("error", ""),
        r["usage"],
        "correct:",
        r["answer"].strip() == "READY",
    )
    s.db.close()
