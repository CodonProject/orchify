"""Read-only workspace information, with optional GitHub CLI lookup."""

import json, os, re, shutil, subprocess


def project_info(root, lookup=False):
    result = dict(name=root.name, directory=str(root.parent), git=False)
    git = shutil.which("git")
    if not git:
        return dict(result, message="未找到 Git")

    def run(*args, cli=git):
        return subprocess.run(
            [cli, *args],
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=6,
            env={
                **os.environ,
                "GIT_OPTIONAL_LOCKS": "0",
                "GIT_TERMINAL_PROMPT": "0",
                "GH_PROMPT_DISABLED": "1",
                "GH_NO_UPDATE_NOTIFIER": "1",
            },
        )

    def read(*args):
        return run("-c", "core.fsmonitor=false", *args)

    try:
        top = read("rev-parse", "--show-toplevel")
        if top.returncode:
            return dict(result, message="未检测到可用 Git 仓库")
        branch = read("branch", "--show-current").stdout.strip()
        head = read("rev-parse", "--verify", "--short", "HEAD").stdout.strip()
        status = read(
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=all",
            "--",
            ".",
        )
        status.check_returncode()
        changes = [x for x in status.stdout.split("\0") if x]
        counts = [0, 0]
        for args in [["HEAD"]] if head else [["--cached"], []]:
            diff = read(
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-renames",
                "--numstat",
                *args,
                "--",
                ".",
            )
            diff.check_returncode()
            for line in diff.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
                    counts[0] += int(parts[0])
                    counts[1] += int(parts[1])
        result.update(
            git=True,
            branch=branch or head or "未提交",
            root=top.stdout.strip(),
            changed=len(changes),
            untracked=sum(x.startswith("??") for x in changes),
            added=counts[0],
            removed=counts[1],
            files=[dict(code=x[:2], path=x[3:]) for x in changes[:100]],
        )
        origin = read("remote", "get-url", "origin").stdout.strip()
        repo = re.fullmatch(
            r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)([\w.-]+/[\w.-]+?)(?:\.git)?/?",
            origin,
            re.I,
        )
        gh = shutil.which("gh")
        if not repo or not branch:
            result.update(pr="需要 GitHub 源仓库和本地分支")
        elif not gh:
            result.update(
                pr="未安装 GitHub CLI", command="winget install --id GitHub.cli -e"
            )
        elif lookup:
            if run("auth", "status", "--hostname", "github.com", cli=gh).returncode:
                result.update(
                    pr="需要登录 github.com",
                    command="gh auth login --hostname github.com",
                )
            else:
                q = run(
                    "pr",
                    "list",
                    "--repo",
                    "github.com/" + repo[1],
                    "--head",
                    branch,
                    "--limit",
                    "1",
                    "--json",
                    "number,title",
                    "--state",
                    "open",
                    cli=gh,
                )
                q.check_returncode()
                rows = json.loads(q.stdout)
                if rows:
                    row = rows[0]
                    result.update(
                        pr=f"#{row['number']} {row['title']}",
                        url=f"https://github.com/{repo[1]}/pull/{int(row['number'])}",
                    )
                else:
                    result.update(pr="当前分支没有打开的变更请求")
        else:
            result.update(query=True)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        result.update(message="状态读取失败或超时，请重试")
    return result
