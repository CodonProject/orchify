import { useState, useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  X,
  Folder,
  GitBranch,
  Files,
  RefreshCw,
  CheckCircle2,
  CircleDashed,
  CircleX,
  ChevronRight,
  GitPullRequest,
  Clock3,
  Settings2,
} from "lucide-react";
import { api, busy, copy, statuses, type Obj } from "./core";
import "./environment.css";

const num = (v: number) =>
  v >= 1e6
    ? (v / 1e6).toFixed(1) + "M"
    : v >= 1000
      ? (v / 1000).toFixed(1) + "k"
      : String(v);
function duration(ms: number) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  return (
    (sec >= 3600 ? Math.floor(sec / 3600) + "小时" : "") +
    (sec >= 60 ? (Math.floor(sec / 60) % 60) + "分" : "") +
    (sec % 60) +
    "秒"
  );
}
export function usageSnapshot(runs: Obj[], c: Obj) {
  const points = runs.flatMap((r) =>
    r.events
      .filter(
        (e) => e.type === "request" && !e.summary && Number.isFinite(e.input),
      )
      .map((e) => ({ ...e, model: r.config.model, window: r.config.window })),
  );
  const latest = points.at(-1);
  const used = latest ? latest.input + (latest.output || 0) : 0;
  const capacity = latest?.window || c.window;
  return {
    points,
    latest,
    used,
    capacity,
    pct: capacity ? (100 * used) / capacity : 0,
  };
}
export function Environment({
  ws,
  c,
  db,
  sid,
  runs,
  open,
  show,
  visible,
  toggle,
}: any) {
  const { points, latest, used, capacity, pct } = usageSnapshot(runs, c);
  return (
    <div className="popbtn envAnchor">
      <button
        className="envTrigger"
        title="环境与上下文"
        aria-label="环境与上下文"
        aria-expanded={visible}
        onClick={toggle}
      >
        <i
          style={{
            background:
              "conic-gradient(var(--accent) " +
              Math.min(100, pct) +
              "%,var(--line) 0)",
          }}
        />
        <span>{latest ? Math.round(pct) + "%" : "环境"}</span>
      </button>
      {visible && (
        <Panel
          key={ws.id + sid}
          dismiss={() => {
            toggle();
            document
              .querySelector<HTMLButtonElement>(".envTrigger")
              ?.focus({ preventScroll: true });
          }}
          {...{
            ws,
            c,
            db,
            sid,
            open,
            show,
            points,
            latest,
            used,
            capacity,
            pct,
          }}
        />
      )}
    </div>
  );
}
function Panel({
  dismiss,
  ws,
  c,
  db,
  sid,
  open,
  show,
  points,
  latest,
  used,
  capacity,
  pct,
}: any) {
  const [timeline, T] = useState(false),
    [query, Q] = useState(false),
    [limit, L] = useState(8),
    [index, I] = useState<number | null>(null);
  const [now, N] = useState(Date.now());
  const {
    data: g,
    error,
    isFetching,
    refetch,
  } = useQuery<Obj>({
    queryKey: ["env", ws.id, query],
    queryFn: () =>
      api(
        "environment/" +
          encodeURIComponent(ws.id) +
          (query ? "?lookup=true" : ""),
      ),
    retry: false,
    refetchOnWindowFocus: false,
  });
  const session = db.runs.filter((r) => r.sid === sid);
  const tools = session.flatMap((r) =>
    r.events.filter((e) => e.type === "tool"),
  );
  const tasks = db.runs
    .filter((r) => busy(r) || r.sid === sid)
    .sort((a, b) => Number(busy(b)) - Number(busy(a)) || b.created - a.created);
  const active = tasks.some(busy);
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => N(Date.now()), 1000);
    return () => clearInterval(t);
  }, [active]);
  const samples = points.slice(-20);
  const peak = Math.max(1, ...samples.map((x) => x.input + x.output));
  const point = index === null ? null : samples[index];
  const desc = (x: Obj) =>
    new Date(x.at).toLocaleTimeString() +
    " · 输入 " +
    x.input +
    " · 输出 " +
    x.output +
    " · 缓存 " +
    (x.cached || 0);
  const metadata = latest ? desc(latest) : "发送消息后展示提供商报告的用量";
  return (
    <section className="pop envPanel" aria-label="环境详情">
      <div className="envLine">
        <b>环境</b>
        <span className="grow" />
        <button aria-label="刷新环境" onClick={() => refetch()}>
          <RefreshCw className={isFetching ? "spin" : ""} />
        </button>
        <button aria-label="关闭环境卡片" onClick={dismiss}>
          <X />
        </button>
      </div>
      <button
        className="envLine"
        onClick={() => open("workspaces")}
        title={ws.path}
      >
        <Folder />
        <strong>{g?.name || ws.name}</strong>
        <span className="clip">· {g?.directory || ws.path}</span>
        <ChevronRight />
      </button>
      {error ? (
        <small>环境读取失败，点击刷新重试</small>
      ) : !g ? (
        <small>正在读取工作区…</small>
      ) : (
        <>
          {g.message && <small>{g.message}</small>}
          {g.git && (
            <>
              <div className="envLine">
                <GitBranch />
                <strong className="clip">{g.branch}</strong>
                <small>项目目录</small>
              </div>
              <details>
                <summary className="envLine">
                  <Files />
                  本地变更 · {g.changed} 个文件
                  <span className="grow" />
                  <em>+{g.added}</em>
                  <em className="removed">−{g.removed}</em>
                  <ChevronRight />
                </summary>
                <small>
                  {g.untracked}{" "}
                  个未跟踪文件。行数只统计已跟踪文件，重命名按增删计。最多展示
                  100 项。
                </small>
                <div className="diffList">
                  {g.files.map((f) => (
                    <div key={f.path}>
                      <code>{f.code}</code> {f.path}
                    </div>
                  ))}
                </div>
              </details>
            </>
          )}
        </>
      )}
      <hr />
      <div className="envLine">
        <b>上下文</b>
        <span className="grow" />
        <button title="调整窗口和预算" onClick={() => open("budget")}>
          <Settings2 />
        </button>
      </div>
      <details>
        <summary className="envLine">
          <strong>
            {latest ? num(used) : "—"} / {num(capacity)} tokens
          </strong>
          <span className="grow" />
          <strong>{latest ? pct.toFixed(1) + "%" : "待采集"}</strong>
          <ChevronRight />
        </summary>
        <small>
          {latest?.model} {metadata}
          。按最近一次主任务请求及当时窗口计算，非精确剩余量。斜纹表示单次输出预留。
        </small>
      </details>
      <div className="contextBar" title={metadata}>
        <i style={{ width: ((latest?.input || 0) * 100) / capacity + "%" }} />
        <i style={{ width: ((latest?.output || 0) * 100) / capacity + "%" }} />
        <u
          style={{
            width:
              Math.min(
                Math.max(0, 100 - pct),
                (100 * (latest?.max_tokens || c.cap)) / capacity,
              ) + "%",
          }}
        />
      </div>
      <div className="envLine">
        <span>近 {samples.length} 次请求</span>
        <span className="grow" />
        <button
          onClick={() => {
            T(!timeline);
            I(null);
          }}
          title="切换时间线与请求增量"
        >
          <Clock3 />
          {timeline ? "时间线" : "增量图"}
          <ChevronRight />
        </button>
      </div>
      {timeline ? (
        <div className="diffList">
          {samples.map((x) => (
            <small key={x.id}>{desc(x)}</small>
          ))}
        </div>
      ) : (
        <div className="chart">
          {samples.map((x, i) => (
            <button
              aria-label={desc(x)}
              key={x.id}
              onClick={() => I(index === i ? null : i)}
              title={desc(x)}
            >
              <i style={{ height: (100 * x.input) / peak + "%" }} />
              <i style={{ height: (100 * x.output) / peak + "%" }} />
            </button>
          ))}
        </div>
      )}
      {!samples.length && <small>收到首个请求的用量后显示趋势</small>}
      {point && <small>{desc(point)}</small>}
      <small className="legend">
        <i />
        输入　
        <i />
        输出　·　主任务，不含压缩请求
      </small>
      <button className="envLine counts" onClick={() => open("tools")}>
        {tools.length} 工具 ·{" "}
        {tools.filter((x) => x.text === "run_command").length} 命令 ·{" "}
        {c.skills?.length || 0} 已选技能 ·{" "}
        {session.filter((r) => r.parent).length} 子 Agent
        <ChevronRight />
      </button>
      <div className="envShortcuts">
        {(
          [
            ["skills", "Skills"],
            ["mcp", "MCP"],
            ["controller", "控制器"],
            ["agents", "子智能体"],
          ] as const
        ).map(([id, name]) => (
          <button key={id} onClick={() => open(id)}>
            {name}
          </button>
        ))}
      </div>
      {g?.git && (
        <>
          <hr />
          <div className="envLine">
            <GitPullRequest />
            变更请求
            <span className="grow" />
            {g.query && <button onClick={() => Q(true)}>查询 GitHub ›</button>}
          </div>
          {g.url ? (
            <a href={g.url} target="_blank" rel="noreferrer">
              {g.pr}
            </a>
          ) : (
            <small>{g.pr}</small>
          )}
          {g.command && (
            <div className="envLine">
              <code className="clip" title={g.command}>
                {g.command}
              </code>
              <button onClick={() => copy(g.command)}>复制</button>
            </div>
          )}
        </>
      )}
      <hr />
      <div className="envLine">
        <b>后台任务</b>
        <small>{tasks.length}</small>
        <span className="grow" />
        <small>本会话及其他运行中任务</small>
      </div>
      {!tasks.length && <small>还没有任务</small>}
      {tasks.slice(0, limit).map((r) => (
        <details key={r.id}>
          <summary className="envLine">
            {busy(r) ? (
              <CircleDashed className="spin" />
            ) : r.state === "done" ? (
              <CheckCircle2 className="good" />
            ) : (
              <CircleX className="removed" />
            )}
            <span className="clip">
              {r.parent ? "↳ " : ""}
              {r.text}
            </span>
            <small>
              {duration((busy(r) ? now : r.updated || r.created) - r.created)}
            </small>
            <ChevronRight />
          </summary>
          <small>
            {statuses[r.state]} · {r.config.model} · {r.usage.requests} 次请求
          </small>
          <button onClick={() => show(r)}>查看任务详情 ›</button>
        </details>
      ))}
      {tasks.length > limit && (
        <button onClick={() => L(limit + 12)}>显示更多任务</button>
      )}
    </section>
  );
}
