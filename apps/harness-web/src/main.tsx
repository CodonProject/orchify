import { SessionMenu, SessionEdit } from "./SessionActions";
import { Environment } from "./Environment";
import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import * as Dialog from "@radix-ui/react-dialog";
import {
  ArrowLeft,
  PanelLeft,
  PanelRight,
  SquarePen,
  Search,
  Archive,
  Settings2,
  Boxes,
  Workflow,
  ArrowUp,
  Plus,
  X,
  Copy,
  ChevronDown,
  ChevronRight,
  Ellipsis,
  FileText,
  Code2,
  Globe,
  ChartNoAxesCombined,
  Square,
  Play,
  Pause,
  RotateCcw,
  Sun,
  Moon,
  SlidersHorizontal,
  GitBranch,
  Pin,
  BrainCircuit,
  Mic,
  MicOff,
  LoaderCircle,
  Cpu,
  FolderOpen,
  Telescope,
  SquareTerminal,
  ListTree,
} from "lucide-react";
import { lazy, Suspense } from "react";
const Rendered = lazy(() => import("./Rendered"));
import "./style.css";
import "./polish.css";
import {
  api,
  ui,
  copy,
  notice,
  defaults,
  effortNames,
  agentTools,
  choose,
  labels,
  statuses,
  toolNames,
  busy,
  key,
  conflicts,
  formatDuration,
  replyRounds,
  researchPatch,
  traceSteps,
  withModelLimits,
  workspaceOf,
  type Obj,
} from "./core";
import { Models, Tools, Harness, Agents, Workspaces } from "./Settings";
import { Persistent, ReasonCard } from "./Reason";
import { Research } from "./Research";
import { ProgressView } from "./Progress";
import { lookupModel, modelSummary } from "./modelCatalog";

const client = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
});
const refresh = () => client.invalidateQueries({ queryKey: ["db"] });
const control = (r: Obj, action: string, data = {}) =>
  api("control/" + r.id + "/" + action, data);

function Brand({ hero = false }) {
  return (
    <svg
      className={hero ? "heroMark" : "brandMark"}
      viewBox="0 0 72 72"
      aria-hidden
    >
      <defs>
        <linearGradient
          id={hero ? "heroG" : "logoG"}
          x1="0"
          y1="0"
          x2="1"
          y2="1"
        >
          <stop stopColor="#b7c9ff" />
          <stop offset=".44" stopColor="#818afa" />
          <stop offset="1" stopColor="#a958ec" />
        </linearGradient>
      </defs>
      {Array.from({ length: 8 }, (_, i) => (
        <path
          key={i}
          transform={"rotate(" + i * 45 + " 36 36)"}
          d="M32 4 C44 2 56 9 60 19 C51 13 40 15 32 23 Q25 29 25 37 L19 31 Q19 15 32 4"
          fill={"url(#" + (hero ? "heroG" : "logoG") + ")"}
          opacity={0.75 + i * 0.035}
        />
      ))}
      <circle cx="36" cy="36" r="10" fill="var(--bg)" />
    </svg>
  );
}
function Rich({ text }: { text: string }) {
  return (
    <Suspense fallback={<div>{text}</div>}>
      <Rendered text={text} />
    </Suspense>
  );
}
function Files({ db, ids, drop }: any) {
  return (
    <div className="files">
      {ids?.map((id: string) => {
        const f = db.files.find((x) => x.id === id);
        if (!f) return null;
        return (
          <div key={id} className="file">
            <a href={"/api/file/" + id} target="_blank" rel="noreferrer">
              {f.mime.startsWith("image") ? (
                <img src={"/api/file/" + id} />
              ) : (
                <FileText size={16} />
              )}{" "}
              <span className="fileName">
                {f.name}
                {typeof f.size === "number" && (
                  <small>
                    {f.size >= 1048576
                      ? (f.size / 1048576).toFixed(1) + " MB"
                      : f.size >= 1024
                        ? Math.ceil(f.size / 1024) + " KB"
                        : f.size + " B"}
                  </small>
                )}
              </span>
            </a>
            {drop && (
              <button aria-label="移除附件" onClick={() => drop(id)}>
                <X size={14} />
              </button>
            )}
          </div>
        );
      })}
    </div>
  );
}
function activityLabel(r: Obj) {
  const e = r.events.at(-1);
  if (r.state !== "running") return statuses[r.state];
  if (e?.type === "tool") return "正在使用 · " + (toolNames[e.text] || e.text);
  if (e?.type === "summary") return "正在压缩上下文";
  if (e?.type === "result") return "正在整理工具结果";
  if (r.partial) return "正在回答";
  return r.config.thinking === "disabled" ? "正在处理" : "正在思考";
}
function formatParams(text?: string) {
  if (!text) return "";
  try {
    return JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    return text;
  }
}
function eventMeta(e: Obj) {
  const parts: string[] = [];
  if (e.type === "request") {
    if (e.messages != null) parts.push(e.messages + " 条消息");
    if (e.tool_count != null) parts.push(e.tool_count + " 个工具");
    if (e.input != null) parts.push("输入 " + e.input);
    if (e.output != null) parts.push("输出 " + e.output);
    if (e.cached) parts.push("缓存 " + e.cached);
    if (e.finish) parts.push(String(e.finish));
    if (e.ms != null) parts.push((e.ms / 1000).toFixed(1) + "s");
  } else {
    if (e.ms != null) parts.push(e.ms + "ms");
    if (e.type === "result" && e.size != null) parts.push(e.size + " 字");
    if (e.type === "warning" && e.tool) parts.push(String(e.tool));
    if (e.type === "diff" && e.path) parts.push(String(e.path));
  }
  return parts.join(" · ");
}
function eventDetail(e: Obj) {
  if (e.params) return formatParams(e.params);
  if (e.type === "request") {
    return [
      e.text,
      "",
      "模型：" + (e.model || "—"),
      "输出上限：" + (e.max_tokens ?? "—"),
      "上下文消息：" + (e.messages ?? "—"),
      "工具定义：" + (e.tool_count ?? "—"),
      ...(e.input != null
        ? [
            "输入 token：" + e.input,
            "输出 token：" + (e.output ?? 0),
            "缓存 token：" + (e.cached ?? 0),
            "结束原因：" + (e.finish || "—"),
            "耗时：" + (e.ms != null ? e.ms + "ms" : "—"),
          ]
        : []),
    ].join("\n");
  }
  const info = eventMeta(e);
  return info ? e.text + "\n\n" + info : e.text;
}
function Thinking({ text, live }: { text: string; live: boolean }) {
  const [manual, setManual] = useState<boolean | null>(null);
  const open = manual === null ? false : manual;
  return (
    <details
      className={"thinking" + (live ? " live" : "")}
      open={open}
      onToggle={(e) => {
        const next = e.currentTarget.open;
        if (next !== open) setManual(next);
      }}
    >
      <summary>
        {live ? (
          <LoaderCircle className="spin" size={14} />
        ) : (
          <BrainCircuit size={14} />
        )}
        <span>深度思考</span>
        <ChevronRight size={14} />
      </summary>
      <pre>{text}</pre>
    </details>
  );
}
function Events({ r, db, events = r.events }: any) {
  return (
    <div className="events">
      {(events || []).map((e: Obj) => (
        <details key={e.id}>
          <summary>
            <span>
              {
                (
                  {
                    request: "模型请求",
                    summary: "上下文摘要",
                    tool: "调用工具",
                    result: "工具结果",
                    approval: "审批",
                    diff: "文件差异",
                    plan: "计划",
                    warning: "提醒",
                    checkpoint: "检查点",
                    artifact: "产物",
                    child: "子智能体",
                  } as Obj
                )[e.type]
              }
            </span>{" "}
            {e.type === "tool"
              ? toolNames[e.text] || e.text
              : e.type === "result"
                ? toolNames[e.name] || e.name || "查看结果"
                : e.type === "request"
                  ? e.text
                      .replace(/^disabled/, "快速")
                      .replace(/^enabled/, "开启思考")
                      .replace(/^auto/, "自动思考")
                      .replace(" · ", " · 输出上限 ")
                  : e.text.slice(0, 54)}
            <small className="evmeta">{eventMeta(e)}</small>
          </summary>
          <pre>{eventDetail(e)}</pre>
          {e.file && <Files db={db} ids={[e.file]} />}
        </details>
      ))}
    </div>
  );
}
function Approval({ r }: any) {
  const [answer, A] = useState("");
  const a = r.approval;
  if (!a) return null;
  return (
    <div className="approval">
      <b>
        {a.question ? "请补充信息" : "需要确认"} · {a.name}
      </b>
      <pre>{a.params}</pre>
      {a.name === "run_command" && (
        <p>命令将在本机执行，可能访问工作区外的文件。请仔细检查。</p>
      )}
      {a.question && (
        <textarea value={answer} onChange={(e) => A(e.target.value)} />
      )}
      <div className="bar">
        <button
          onClick={() => control(r, "approval", { id: a.id, reply: false })}
        >
          拒绝
        </button>
        <button
          className="primary"
          onClick={() =>
            control(r, "approval", {
              id: a.id,
              reply: a.question ? answer : true,
            })
          }
        >
          {a.question ? "发送" : "允许一次"}
        </button>
      </div>
    </div>
  );
}
function Actions({ r }: any) {
  return (
    <div className="bar">
      {r.state === "interrupted" && !r.parent && (
        <button
          onClick={() => {
            if (
              confirm(
                "请检查已完成的写入。恢复会从最新检查点继续。已有工具记录时仅开放只读工具。",
              )
            )
              control(r, "recover", { ack: true });
          }}
        >
          <RotateCcw />
          恢复
        </button>
      )}
      {busy(r) && (
        <>
          {["paused", "running", "waiting"].includes(r.state) &&
            r.config.persistent !== "native" && (
              <button
                onClick={() =>
                  control(r, r.state === "paused" ? "resume" : "pause")
                }
              >
                {r.state === "paused" ? <Play /> : <Pause />}
                {r.state === "paused" ? "继续" : "暂停"}
              </button>
            )}
          <button onClick={() => control(r, "stop")}>
            <Square />
            停止
          </button>
        </>
      )}
    </div>
  );
}
function Inspector({ db, r, close, open }: any) {
  const ws = r ? workspaceOf(db, r.config) : null;
  const wsName = r?.workspace?.name || ws?.name || "默认工作区";
  const wsPath = r?.workspace?.path || ws?.path || db.workspace || "";
  const provider = r
    ? db.providers.find((x: Obj) => x.id === r.config.provider) || null
    : null;
  return (
    <aside className="inspector">
      <div className="bar">
        <b>运行检查器</b>
        <div className="grow" />
        <button aria-label="关闭检查器" onClick={close}>
          <X />
        </button>
      </div>
      {!r ? (
        <p>发送消息后，这里会显示任务进度、用量和工具记录。</p>
      ) : (
        <>
          <section>
            <span className="eyebrow">
              {r.parent ? "子智能体" : "主 Agent"} · {statuses[r.state]}
            </span>
            <h3>{r.config.model}</h3>
            <Actions r={r} />
            <p>
              {effortNames[r.config.effort] || r.config.effort} ·{" "}
              {r.config.mode === "research"
                ? "深度研究任务"
                : r.config.persistent === "off"
                  ? "单次任务"
                  : "Harness 持续任务"}
            </p>
            <div className="metrics">
              {[
                ["输入", r.usage.input],
                ["输出", r.usage.output],
                ["工作方式", r.config.thinking],
                ["缓存读取", r.usage.cached],
                ["工具", r.usage.tools || 0],
                [
                  "请求",
                  r.usage.requests +
                    " / " +
                    (r.config.unlimited ? "∞" : r.config.requests),
                ],
              ].map(([n, v]) => (
                <div key={n}>
                  <small>{n}</small>
                  <strong>{v.toLocaleString()}</strong>
                </div>
              ))}
            </div>
            {!r.config.unlimited && (
              <progress max={r.config.tokens} value={r.usage.output} />
            )}
            <small>
              输出预算{" "}
              {r.config.unlimited ? "不限" : r.config.tokens.toLocaleString()} ·{" "}
              {r.usage.cost ? "估算费用 " + r.usage.cost.toFixed(5) : "未计价"}
            </small>
            {r.deadline && r.config.persistent !== "off" && (
              <p>本地截止 {new Date(r.deadline).toLocaleString()}</p>
            )}
          </section>
          <section>
            <h4>运行详情</h4>
            <div className="kv">
              {[
                ["运行 ID", r.id.slice(0, 8)],
                ["工作区", wsName + (wsPath ? " · " + wsPath : "")],
                [
                  "提供商",
                  (provider?.name || r.config.provider) +
                    (provider?.protocol ? " · " + provider.protocol : ""),
                ],
                [
                  "思考",
                  r.config.thinking +
                    (r.config.thinking === "enabled"
                      ? " · " + (r.config.level || "默认")
                      : ""),
                ],
                [
                  "输出上限",
                  r.config.unlimited ? "不限" : String(r.config.cap),
                ],
                ["工具调用", (r.usage?.tools ?? 0) + " 次 · 不限额"],
                [
                  "上下文窗口",
                  r.config.window
                    ? r.config.window.toLocaleString() + " tokens"
                    : "—",
                ],
                [
                  "结束原因",
                  r.stop_reason || r.error || (busy(r) ? "进行中" : "—"),
                ],
                ["创建时间", new Date(r.created).toLocaleString()],
                ["更新时间", new Date(r.updated).toLocaleString()],
                ...(r.work?.length
                  ? [
                      [
                        "任务进度",
                        r.work.filter((x: Obj) => x.state === "complete")
                          .length +
                          " / " +
                          r.work.length,
                      ],
                    ]
                  : []),
                ...(r.thinking
                  ? [["思考字数", r.thinking.length.toLocaleString() + " 字"]]
                  : []),
                ...(r.tool_budget
                  ? [["工具预算", JSON.stringify(r.tool_budget)]]
                  : []),
              ].map(([n, v]) => (
                <div key={n}>
                  <small>{n}</small>
                  <span>{v}</span>
                </div>
              ))}
            </div>
            <details>
              <summary>完整运行配置</summary>
              <pre>{JSON.stringify(r.config, null, 2)}</pre>
            </details>
          </section>
          {r.parent ? (
            <section>
              <b>委派任务</b>
              <p>{r.text}</p>
              <Rich text={r.answer || r.partial || r.error || ""} />
            </section>
          ) : (
            <section>
              <div className="bar">
                <b>子 Agent</b>
                <div className="grow" />
                <button onClick={() => open("harness")}>
                  <SlidersHorizontal />
                  Harness 设置
                </button>
                <button onClick={() => open("agents")}>
                  <Plus />
                  角色
                </button>
              </div>
              {db.runs
                .filter((x) => x.parent === r.id)
                .map((x) => (
                  <div className="sub" key={x.id}>
                    <small>
                      ↳ {x.config.model} · {statuses[x.state]}
                    </small>
                    <p>{x.text}</p>
                    <Actions r={x} />
                    <Rich text={x.answer || x.partial || x.error || ""} />
                    <Events db={db} r={x} />
                  </div>
                ))}
            </section>
          )}
          <section>
            <h4>执行记录</h4>
            <Events db={db} r={r} />
            {r.trace && (
              <details>
                <summary>
                  Harness 决策
                  {r.trace.reason ? " · " + r.trace.reason : ""}
                  {r.trace.active_level ? " · " + r.trace.active_level : ""}
                </summary>
                <pre>{JSON.stringify(r.trace, null, 2)}</pre>
              </details>
            )}
          </section>
        </>
      )}
    </aside>
  );
}
const titles: Obj = {
  models: "模型与连接",
  persistent: "持续运行",
  research: "深度研究",
  progress: "任务进度",
  tools: "工具中心",
  skills: "技能",
  mcp: "MCP 服务",
  controller: "Harness 控制器",
  harness: "Harness 设置",
  budget: "窗口与预算",
  agents: "子 Agent",
  workspaces: "工作区",
  memory: "会话记忆",
  search: "搜索会话",
};
const pages = [
  ["models", Cpu, "配置模型、服务地址和输入能力"],
  ["tools", Boxes, "选择可用工具，管理技能和 MCP 服务"],
  ["harness", SlidersHorizontal, "调整编排强度、验证策略与用量上限"],
  ["agents", Workflow, "管理可委派的角色、模型和工具权限"],
  ["workspaces", FolderOpen, "选择当前会话读写文件的目录"],
] as const;
const starters = [
  ["分析文件", "请分析我提供的文件，提取关键发现并标注依据。", FileText],
  ["编写代码", "请帮我实现以下功能，并补充测试：", Code2],
  ["调研主题", "请调研以下主题，比较不同观点并附上来源：", Globe],
  ["制定计划", "请为下面的目标制定一份可执行的分步计划：", ChartNoAxesCombined],
  [
    "深度研究",
    "请深度研究以下主题，联网检索多个来源，交叉验证并撰写带引用的报告：",
    Telescope,
  ],
] as const;
function App() {
  const { data: db, error } = useQuery<Obj>({
    queryKey: ["db"],
    queryFn: () => api("state"),
  });
  const { modal, toast, set } = ui();
  const [sid, S] = useState(localStorage.getItem("sid") || ""),
    [left, L] = useState(innerWidth > 800),
    [right, R] = useState(false),
    [menu, M] = useState<{
      id: string;
      anchor: HTMLElement;
      source: string;
    } | null>(null),
    [editSession, edit] = useState<{ s: Obj; action: string } | null>(null),
    [pop, P] = useState(""),
    [find, F] = useState(""),
    [archive, A] = useState(false),
    [light, theme] = useState(localStorage.getItem("theme") === "light"),
    [online, O] = useState(false),
    [focusRun, focus] = useState(""),
    [sending, sendBusy] = useState(false),
    [drafts, D] = useState<Record<string, Obj>>({}),
    [drag, dragging] = useState(false),
    [mic, record] = useState(false);
  const file = useRef<HTMLInputElement>(null),
    box = useRef<HTMLTextAreaElement>(null),
    feed = useRef<HTMLDivElement>(null),
    rec = useRef<MediaRecorder | null>(null),
    follow = useRef(true),
    draftTimer = useRef(0);
  function open(v: string) {
    set({ modal: v });
    P("");
    M(null);
  }
  useEffect(() => {
    document.documentElement.dataset.theme = light ? "light" : "dark";
    localStorage.setItem("theme", light ? "light" : "dark");
  }, [light]);
  useEffect(() => {
    const small = matchMedia("(max-width: 800px)");
    const adapt = () => {
      L(!small.matches);
      R(false);
      M(null);
    };
    small.addEventListener("change", adapt);
    const es = new EventSource("/api/events");
    es.onmessage = (e) => {
      O(true);
      if (client.getQueryData<Obj>(["db"])?.seq !== +e.data) refresh();
    };
    es.onerror = () => O(false);
    return () => {
      small.removeEventListener("change", adapt);
      es.close();
    };
  }, []);
  useEffect(() => {
    function down(e: KeyboardEvent) {
      if (e.key === "Escape") {
        M(null);
        P("");
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "k") {
        e.preventDefault();
        open("search");
      }
    }
    document.addEventListener("keydown", down);
    return () => document.removeEventListener("keydown", down);
  }, []);
  const all: Obj[] = db?.sessions || [],
    session = all.find((x) => x.id === sid);
  const local = drafts[sid] || {};
  const v = { ...session, ...local };
  const env = db?.providers.find((x) => x.id === "env");
  const first = db?.providers[0];
  const rawBase: Obj =
    v.config ||
    (env
      ? { ...defaults, provider: "env", model: env.model, thinking: "disabled" }
      : first
        ? choose(defaults, first)
        : defaults);
  const base: Obj = v.config ? v.config : withModelLimits(rawBase);
  const p =
    db?.providers.find((x) => x.id === base.provider) || db?.providers[0];
  const withAgentTools: Obj =
    base.agentToolsVersion || !p?.tools
      ? base
      : {
          ...base,
          agentToolsVersion: 1,
          tools: [
            ...new Set([
              ...base.tools,
              ...agentTools.filter((n) => db?.toolset.includes(n)),
            ]),
          ],
        };
  const withResearchCmds: Obj =
    withAgentTools.mode === "research" &&
    !withAgentTools.commandToolsVersion &&
    p?.tools
      ? {
          ...withAgentTools,
          commandToolsVersion: 1,
          tools: [
            ...new Set([
              ...withAgentTools.tools,
              "run_command",
              "start_command",
              "wait_command",
              "command_status",
              "stop_command",
            ]),
          ],
        }
      : withAgentTools;
  const c: Obj =
    withResearchCmds.mode === "research" &&
    !withResearchCmds.patchToolsVersion &&
    p?.tools
      ? {
          ...withResearchCmds,
          patchToolsVersion: 1,
          tools: [...new Set([...withResearchCmds.tools, "apply_patch"])],
        }
      : withResearchCmds;
  const ws = workspaceOf(db, c);
  const draft = v.draft || "",
    attachments: string[] = v.attachments || [];
  const runs: Obj[] = (db?.runs || [])
    .filter((x) => x.sid === sid && !x.parent)
    .sort((a, b) => a.created - b.created);
  const live = runs.find(busy),
    last = runs.at(-1),
    selected = db?.runs.find((x) => x.sid === sid && x.id === focusRun) || last;
  const pending = db?.runs.filter((x) => x.sid === sid && x.approval) || [];
  useEffect(() => {
    if (box.current) {
      box.current.style.height = "0";
      box.current.style.height = Math.min(box.current.scrollHeight, 220) + "px";
    }
  }, [draft, sid]);
  useEffect(() => {
    if (follow.current && feed.current)
      feed.current.scrollTop = feed.current.scrollHeight;
  }, [db?.seq, sid]);
  if (!db)
    return (
      <div className="loading">
        <Brand hero />
        <h3>{error ? "无法连接本地服务" : "正在打开工作区"}</h3>
        <p>Orchify Harness · 127.0.0.1</p>
        {error && <button onClick={() => location.reload()}>重新连接</button>}
      </div>
    );
  const list = all
    .filter((x) => !!x.archived === archive)
    .sort(
      (a, b) =>
        Number(!!b.pinned) - Number(!!a.pinned) || b.updated - a.updated,
    );
  function change(data: Obj, id = sid) {
    D((old) => ({ ...old, [id]: { ...old[id], ...data } }));
    if (id) {
      if ("draft" in data) {
        clearTimeout(draftTimer.current);
        draftTimer.current = window.setTimeout(
          () => api("config/sessions", { id, ...data }),
          250,
        );
      } else api("config/sessions", { id, ...data });
    }
  }
  function patch(patch: Obj) {
    let config = { ...c, ...patch };
    if (patch.persistent === "off") config.mode = "chat";
    if (config.mode === "research") config.persistent = "harness";
    else if (patch.mode === "chat" && c.mode === "research")
      config.persistent = "off";
    if (config.persistent === "off") config.mode = "chat";
    if (config.persistent === "harness") {
      config.unlimited = true;
      config.interval = 0;
      config = withModelLimits(config);
    }
    change({ config });
  }
  function switchTo(id: string) {
    if (sid && drafts[sid]?.draft !== undefined) {
      clearTimeout(draftTimer.current);
      api("config/sessions", { id: sid, draft });
    }
    S(id);
    localStorage.setItem("sid", id);
    focus("");
    open("");
    follow.current = true;
    if (innerWidth <= 800) L(false);
  }
  function newChat() {
    switchTo("");
    A(false);
    D((old) => ({
      ...old,
      "": {
        config: {
          ...c,
          persistent: "off",
          mode: "chat",
          commandPolicy: "ask",
          unlimited: false,
        },
      },
    }));
    setTimeout(() => box.current?.focus(), 50);
  }
  async function mutate(s: Obj, mod: string, name?: string) {
    M(null);
    if ((mod === "delete" || mod === "title") && name === undefined) {
      edit({ s, action: mod });
      return;
    }
    if (mod === "delete") {
      if (s.id === sid) clearTimeout(draftTimer.current);
      await api("data/sessions/" + s.id, undefined, "DELETE");
      if (s.id === sid) {
        D((old) => ({ ...old, [s.id]: {} }));
        S("");
        localStorage.removeItem("sid");
      }
      await refresh();
      notice("会话已删除");
      return;
    }
    if (mod === "fork") {
      const x = await api("config/sessions", {
        fork: s.id,
        title: s.title + " · 分支",
      });
      await refresh();
      switchTo(x.id);
      return;
    }
    await api("config/sessions", {
      id: s.id,
      [mod]: mod === "title" ? name : !s[mod],
    });
    await refresh();
    if (mod === "archived") notice(s.archived ? "会话已恢复" : "已移至归档");
  }
  async function upload(files: FileList | File[]) {
    const ids = [...attachments];
    for (const f of files) {
      const body = new FormData();
      body.append("file", f);
      ids.push((await api("upload", body)).id);
    }
    change({ attachments: ids });
    P("");
  }
  async function transcribe() {
    if (mic) {
      rec.current?.stop();
      record(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const media = new MediaRecorder(stream);
      rec.current = media;
      const chunks: Blob[] = [];
      media.ondataavailable = (e) => chunks.push(e.data);
      media.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const ctx = new AudioContext();
        const b = await ctx.decodeAudioData(
          await new Blob(chunks).arrayBuffer(),
        );
        const samples = b.getChannelData(0);
        const wav = new ArrayBuffer(44 + samples.length * 2),
          dv = new DataView(wav);
        function tag(i: number, s: string) {
          for (const ch of s) dv.setUint8(i++, ch.charCodeAt(0));
        }
        tag(0, "RIFF");
        dv.setUint32(4, wav.byteLength - 8, true);
        tag(8, "WAVEfmt ");
        dv.setUint32(16, 16, true);
        dv.setUint16(20, 1, true);
        dv.setUint16(22, 1, true);
        dv.setUint32(24, b.sampleRate, true);
        dv.setUint32(28, b.sampleRate * 2, true);
        dv.setUint16(32, 2, true);
        dv.setUint16(34, 16, true);
        tag(36, "data");
        dv.setUint32(40, samples.length * 2, true);
        samples.forEach((x, i) =>
          dv.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 32767, true),
        );
        await ctx.close();
        await upload([new File([wav], "recording.wav", { type: "audio/wav" })]);
      };
      media.start();
      record(true);
    } catch {
      notice("无法访问麦克风，请检查浏览器权限");
    }
  }
  async function send() {
    if (sending || live || (!draft.trim() && !attachments.length)) return;
    const payload = withModelLimits(
      c.persistent === "harness" ? { ...c, unlimited: true } : c,
    );
    if (!p) {
      open("models");
      return;
    }
    if (p.id !== c.provider) {
      notice("连接已移除，请重新选择模型");
      open("models");
      return;
    }
    if (
      conflicts(
        c,
        p,
        db!.files.filter((x) => attachments.includes(x.id)),
      )
    ) {
      notice("当前模型不支持所选附件，请切换模型或移除附件");
      return;
    }
    if (payload.cap >= payload.window) {
      notice("单次输出需小于上下文窗口，请调整预算");
      open("budget");
      return;
    }
    if (c.tools.includes("delegate") && !c.delegate) {
      notice("请先选定委派角色，或使用临时子智能体");
      open("tools");
      return;
    }
    if (
      autoRun &&
      c.commandPolicy !== "full" &&
      (c.tools.some((n) =>
        [
          "run_command",
          "write_file",
          "edit_file",
          "browse_page",
          "delegate",
        ].includes(n),
      ) ||
        c.mcp?.length)
    ) {
      if (
        !confirm(
          "持续运行会自动批准当前启用的工具，可能写入文件、运行命令或联网。确认本次自动执行？取消后可以切换为按策略审批。",
        )
      ) {
        P("policy");
        return;
      }
    }
    sendBusy(true);
    P("");
    clearTimeout(draftTimer.current);
    try {
      const id = session
        ? sid
        : (await api("config/sessions", { title: "新对话", config: payload }))
            .id;
      const r = await api("run", {
        sid: id,
        text: draft.trim() || "请分析所附文件。",
        config: payload,
        key: key(),
        files: attachments,
      });
      follow.current = true;
      focus(r.id);
      D((old) => ({
        ...old,
        [sid]: { config: payload, draft: "", attachments: [] },
        [id]: { config: payload, draft: "", attachments: [] },
      }));
      S(id);
      localStorage.setItem("sid", id);
      await refresh();
    } finally {
      sendBusy(false);
    }
  }
  function toggleMenu(s: Obj, anchor: HTMLElement, source: string) {
    P("");
    M((m) => (m?.anchor === anchor ? null : { id: s.id, anchor, source }));
  }
  function sessionActions(s: Obj, source: string) {
    if (!menu || menu.id !== s.id || menu.source !== source) return null;
    return (
      <SessionMenu
        anchor={menu.anchor}
        session={s}
        running={db!.runs.some((r) => r.sid === s.id && busy(r))}
        close={() => M(null)}
        select={(action) => mutate(s, action)}
      />
    );
  }
  function sessionButton(s: Obj, source = "side") {
    const running = db!.runs.find((x) => x.sid === s.id && busy(x));
    return (
      <div
        key={s.id}
        className={"session " + (s.id === sid ? "picked" : "")}
        onContextMenu={(e) => {
          e.preventDefault();
          toggleMenu(
            s,
            e.currentTarget.querySelector<HTMLButtonElement>(".sessionMore")!,
            source,
          );
        }}
      >
        <button
          title={s.title}
          aria-current={s.id === sid ? "page" : undefined}
          onClick={() => switchTo(s.id)}
        >
          {s.pinned && <Pin size={13} />}
          <span>{s.title}</span>
          {running && (
            <i
              className={"dot " + (running.state === "approval" ? "amber" : "")}
            />
          )}
        </button>
        <button
          aria-label="会话操作"
          title={"操作 · " + s.title}
          className="sessionMore"
          aria-haspopup="menu"
          aria-expanded={menu?.id === s.id && menu?.source === source}
          onClick={(e) => toggleMenu(s, e.currentTarget, source)}
        >
          <Ellipsis />
        </button>
        {sessionActions(s, source)}
      </div>
    );
  }
  const section =
    (
      {
        skills: "tools",
        mcp: "tools",
        controller: "harness",
        budget: "harness",
      } as Obj
    )[modal] || modal;
  const page = pages.find(([key]) => key === section);
  const policies = [
    ["ask", "请求批准", "写入、执行命令和浏览器操作前询问"],
    ["safe", "帮我批准", "仅自动放行 dir、dir /b、dir /a、cd、ver"],
    ["full", "全部放行", "自动批准已启用的工具，包括命令、写入、MCP 和子任务"],
  ];
  const autoRun = c.persistent === "harness" && !c.respectApproval;
  const policy = autoRun ? "auto" : c.commandPolicy || "ask";
  function dismissPop() {
    const trigger = document.querySelector<HTMLButtonElement>(
      pop === "policy" ? ".policy" : ".model",
    );
    P("");
    trigger?.focus({ preventScroll: true });
  }
  const shared = { db, c, p, patch, open, close: () => open(""), run: live };
  const inspector = () => {
    R(!right);
    if (innerWidth <= 800) L(false);
  };
  const mode = !p
    ? "未配置"
    : c.mode === "research"
      ? "深度研究"
      : c.persistent !== "off"
        ? "持续运行"
        : p.mode === "levels"
          ? labels[c.level] || c.level
          : p.mode !== "none"
            ? c.thinking === "disabled"
              ? "快速"
              : c.thinking === "enabled"
                ? "思考"
                : "自动"
            : "";
  return (
    <div
      className={"app " + (left ? "hasLeft " : "") + (right ? "hasRight" : "")}
      onPointerDown={(e) => {
        if (
          !(e.target as Element).closest(
            ".pop,.session,.popbtn,.sessionMenu,.title",
          )
        ) {
          P("");
          M(null);
        }
      }}
    >
      {(left || right) && (
        <div
          className="shade"
          onClick={() => {
            L(false);
            R(false);
          }}
        />
      )}
      {left && (
        <aside className="sidebar">
          <div className="brand">
            <Brand />
            Orchify
            <span className="grow" />
            <button title="收起侧栏" onClick={() => L(false)}>
              <PanelLeft />
            </button>
          </div>
          <button className="new" onClick={newChat}>
            <SquarePen />
            新建对话
            <span className="grow" />
            <Plus size={15} />
          </button>
          <button onClick={() => open("search")}>
            <Search />
            搜索会话
            <span className="grow" />
            <kbd>Ctrl K</kbd>
          </button>
          <button onClick={() => open("tools")}>
            <Boxes />
            工具中心
          </button>
          <button onClick={() => open("workspaces")}>
            <FolderOpen />
            工作区
          </button>
          <button onClick={() => open("progress")}>
            <ListTree />
            任务进度
          </button>
          <button onClick={() => open("harness")}>
            <SlidersHorizontal />
            Harness 设置
          </button>
          <button onClick={() => open("agents")}>
            <Workflow />子 Agent
          </button>
          <div className="bar sectionlabel">
            {archive ? "已归档" : "最近会话"}
            <div className="grow" />
            <button
              title={archive ? "返回" : "已归档"}
              onClick={() => A(!archive)}
            >
              <Archive size={15} />
            </button>
          </div>
          <div className="history">
            {list.map((s, i) => (
              <div key={s.id}>
                {s.pinned && !i && <small className="listGroup">已置顶</small>}
                {!s.pinned && list[i - 1]?.pinned && (
                  <small className="listGroup">其他会话</small>
                )}
                {sessionButton(s)}
              </div>
            ))}
            {!list.length && (
              <small>{archive ? "暂无归档" : "你的对话会保存在本机"}</small>
            )}
          </div>
          <button className="bottom" onClick={() => open("models")}>
            <div className="avatar">
              <Cpu />
            </div>
            <div className="grow">
              模型与连接
              <small>
                {db.providers.length} 个提供商 ·{" "}
                {online ? "服务在线" : "重新连接中"}
              </small>
            </div>
            <Settings2 size={17} />
          </button>
        </aside>
      )}
      <main
        onDragOver={(e) => {
          e.preventDefault();
          dragging(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node))
            dragging(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          dragging(false);
          upload(e.dataTransfer.files);
        }}
      >
        {drag && (
          <div className="drop">
            <div>
              <FileText />
              松开以添加附件
            </div>
          </div>
        )}
        <header>
          {!left && (
            <>
              <button
                title="打开侧栏"
                onClick={() => {
                  L(true);
                  if (innerWidth <= 800) R(false);
                }}
              >
                <PanelLeft />
              </button>
              <button title="新建对话" onClick={newChat}>
                <SquarePen />
              </button>
            </>
          )}
          <button
            className="title"
            aria-haspopup={session ? "menu" : "dialog"}
            aria-expanded={menu?.source === "header"}
            title={session?.title}
            onClick={(e) =>
              session
                ? toggleMenu(session, e.currentTarget, "header")
                : open("models")
            }
          >
            {session?.title || "Orchify"}
            <ChevronDown size={15} />
          </button>
          {session && sessionActions(session, "header")}
          <button
            className="wspill"
            title={"工作区 · " + ws.path}
            onClick={() => open("workspaces")}
          >
            <FolderOpen size={14} />
            <span>{ws.name}</span>
          </button>
          <span className="grow" />
          <Environment
            {...{ ws, c, db, sid, runs, open }}
            visible={pop === "env"}
            toggle={() => P(pop === "env" ? "" : "env")}
            show={(r: Obj) => {
              P("");
              if (r.sid !== sid) switchTo(r.sid);
              focus(r.id);
              R(true);
            }}
          />
          <button title="任务进度" onClick={() => open("progress")}>
            <ListTree />
          </button>
          <button title="切换主题" onClick={() => theme(!light)}>
            {light ? <Moon /> : <Sun />}
          </button>
          {sid && (
            <button title="会话记忆" onClick={() => open("memory")}>
              <BrainCircuit />
            </button>
          )}
          <button
            className={right ? "lit" : ""}
            title="运行检查器"
            onClick={inspector}
          >
            <PanelRight />
          </button>
        </header>
        <div
          ref={feed}
          className={"feed " + (!runs.length ? "empty" : "")}
          onScroll={(e) => {
            const t = e.currentTarget;
            follow.current = t.scrollHeight - t.scrollTop - t.clientHeight < 95;
          }}
        >
          <div className="column">
            {session?.history?.length > 0 && (
              <details className="branch">
                <summary>分支继承的 {session!.history.length} 条消息</summary>
                {session!.history.map((m, i) => (
                  <div key={i}>
                    <b>{m.role === "user" ? "你" : "Agent"}</b>
                    <Rich text={m.content} />
                  </div>
                ))}
              </details>
            )}
            {!runs.length ? (
              <div className="hero">
                <Brand hero />
                <h1>今天想完成什么？</h1>
                <div className="heroHint">
                  {p
                    ? "描述目标、添加文件，或从下方选择任务"
                    : "连接模型后，即可开始对话"}
                </div>
                {!p && (
                  <button
                    className="primary connect"
                    onClick={() => open("models")}
                  >
                    添加模型连接
                  </button>
                )}
              </div>
            ) : (
              runs.map((r) => {
                const rounds = replyRounds(r);
                return (
                  <article key={r.id}>
                    <div className="user">
                      <Files db={db} ids={r.files} />
                      {r.text}
                    </div>
                    {rounds.map((round, i) => {
                      const last = i === rounds.length - 1;
                      const roundEvents = round.events || [];
                      const steps = traceSteps(roundEvents);
                      const hasTrace = steps.length > 0 || !!round.thinking;
                      const end =
                        round.endedAt ||
                        (round.live ? Date.now() : r.updated || Date.now());
                      const elapsed = formatDuration(
                        Math.max(
                          0,
                          end - (round.startedAt || r.created || end),
                        ),
                      );
                      const stateLabel = round.live
                        ? activityLabel(r)
                        : last && !busy(r)
                          ? statuses[r.state] || r.state
                          : "已完成";
                      return (
                        <div
                          className={
                            "assistant" + (round.live ? " liveRound" : "")
                          }
                          key={round.key}
                        >
                          <div className="speaker">
                            <Brand />
                            <div className="speakerText">
                              <b>{r.config.model}</b>
                              <button
                                className="speakerStatus"
                                title="查看运行详情和用量"
                                onClick={() => {
                                  focus(r.id);
                                  R(true);
                                }}
                              >
                                {round.live && (
                                  <LoaderCircle className="spin" size={12} />
                                )}
                                {stateLabel}
                                {elapsed ? " · " + elapsed : ""}
                                {rounds.length > 1
                                  ? " · 第 " + (i + 1) + " 轮"
                                  : ""}
                                <ChevronDown size={13} />
                              </button>
                            </div>
                          </div>
                          {hasTrace && (
                            <details className="trace" open={!!round.live}>
                              <summary className="traceSummary">
                                <SquareTerminal size={14} />
                                <span>运行过程</span>
                                {steps.length > 0 && (
                                  <small>{steps.length} 步</small>
                                )}
                                <ChevronRight size={14} />
                              </summary>
                              <div className="traceBody">
                                {round.thinking && (
                                  <Thinking
                                    text={round.thinking}
                                    live={!!round.live && !round.text}
                                  />
                                )}
                                {steps.map((step) => (
                                  <details
                                    className={
                                      "traceStep" +
                                      (step.error ? " error" : "")
                                    }
                                    key={step.key}
                                  >
                                    <summary>
                                      {step.running ? (
                                        <LoaderCircle
                                          className="spin"
                                          size={14}
                                        />
                                      ) : (
                                        <SquareTerminal size={14} />
                                      )}
                                      <span>{step.title}</span>
                                      <ChevronRight size={13} />
                                    </summary>
                                    {(step.input ||
                                      step.diff ||
                                      step.output) && (
                                      <div className="traceDetail">
                                        {step.input && <pre>{step.input}</pre>}
                                        {step.diff && (
                                          <pre className="traceDiff">
                                            {step.diff}
                                          </pre>
                                        )}
                                        {step.output && (
                                          <pre className="traceOutput">
                                            {step.output}
                                          </pre>
                                        )}
                                      </div>
                                    )}
                                  </details>
                                ))}
                                {roundEvents.length > 0 && (
                                  <details className="traceRaw">
                                    <summary>
                                      原始记录 · {roundEvents.length} 条
                                    </summary>
                                    <Events
                                      r={r}
                                      db={db}
                                      events={roundEvents}
                                    />
                                  </details>
                                )}
                              </div>
                            </details>
                          )}
                          {last &&
                            r.events
                              .filter((e) => e.type === "child")
                              .map((e) => (
                                <button
                                  className="step"
                                  key={e.id}
                                  onClick={() => {
                                    focus(e.child);
                                    R(true);
                                  }}
                                >
                                  ↳ {e.text} ·{" "}
                                  {statuses[
                                    db.runs.find((x) => x.id === e.child)?.state
                                  ] || "子智能体"}{" "}
                                  <ChevronRight />
                                </button>
                              ))}
                          {round.text ? (
                            <Rich text={round.text} />
                          ) : round.live && !hasTrace ? (
                            <div className="liveReply">
                              <LoaderCircle className="spin" />
                              {activityLabel(r)}
                            </div>
                          ) : null}
                          {roundEvents.some((e: Obj) => e.file) && (
                            <Files
                              db={db}
                              ids={roundEvents
                                .filter((e: Obj) => e.file)
                                .map((e: Obj) => e.file)}
                            />
                          )}
                          {last && r.error && (
                            <p className="error">{r.error}</p>
                          )}
                          {last && !busy(r) && (
                            <div className="bar actions">
                              <button
                                title="复制"
                                onClick={() => copy(round.text || r.answer)}
                              >
                                <Copy />
                              </button>
                              <button
                                title="重新编辑"
                                onClick={() => {
                                  change({
                                    draft: r.text,
                                    attachments: r.files,
                                  });
                                  box.current?.focus();
                                }}
                              >
                                <RotateCcw />
                              </button>
                              <button
                                title="创建分支"
                                onClick={() => mutate(session!, "fork")}
                              >
                                <GitBranch />
                              </button>
                              <Actions r={r} />
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </article>
                );
              })
            )}
          </div>
        </div>
        <div className={"composeArea " + (!runs.length ? "center" : "")}>
          <div className="column">
            {pending.map((r) => (
              <Approval key={r.approval.id} r={r} />
            ))}
            {(c.unlimited || autoRun || c.commandPolicy === "full") && (
              <div className="runNotice">
                <button onClick={() => open("budget")}>
                  {c.unlimited
                    ? "不限任务预算 · 按量计费"
                    : c.requests + " 次请求 · " + c.minutes + " 分钟"}
                </button>
                {(autoRun || c.commandPolicy === "full") && (
                  <button onClick={() => P("policy")}>
                    已启用工具自动放行 ›
                  </button>
                )}
              </div>
            )}
            <div className="composer">
              <Files
                db={db}
                ids={attachments}
                drop={(id) =>
                  change({ attachments: attachments.filter((x) => x !== id) })
                }
              />
              <textarea
                ref={box}
                rows={1}
                aria-label="消息"
                value={draft}
                placeholder={
                  live
                    ? "任务正在运行，可以先写下一条消息…"
                    : "给 Orchify 发送消息，或拖入文件…"
                }
                onPaste={(e) => {
                  if (e.clipboardData.files.length) {
                    e.preventDefault();
                    upload(e.clipboardData.files);
                  }
                }}
                onChange={(e) => change({ draft: e.target.value })}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  ) {
                    e.preventDefault();
                    send();
                  }
                }}
              />
              <div className="bar controls">
                <input
                  hidden
                  ref={file}
                  type="file"
                  multiple
                  onChange={(e) => {
                    if (e.target.files) upload(Array.from(e.target.files));
                    e.target.value = "";
                  }}
                />
                <button title="添加附件" onClick={() => file.current?.click()}>
                  <Plus size={22} />
                </button>
                <div className="popbtn">
                  <button
                    className={"policy " + policy}
                    title="工具审批"
                    onClick={() => P(pop === "policy" ? "" : "policy")}
                  >
                    {autoRun
                      ? "持续运行自动放行"
                      : policy === "all"
                        ? "仅命令放行"
                        : policies.find((x) => x[0] === policy)?.[1]}
                  </button>
                  {pop === "policy" && (
                    <div className="pop quick approvals">
                      <div className="popTitle">
                        <small>工具审批 · 当前会话</small>
                        <button aria-label="关闭审批菜单" onClick={dismissPop}>
                          <X size={16} />
                        </button>
                      </div>
                      {c.persistent === "harness" && (
                        <button
                          className="full"
                          onClick={() => {
                            patch({ respectApproval: false });
                            P("");
                          }}
                        >
                          持续运行自动放行 {autoRun ? "✓" : ""}
                        </button>
                      )}
                      {policies.map(([id, name, desc]) => (
                        <button
                          key={id}
                          className={id}
                          onClick={() => {
                            if (
                              id === "full" &&
                              policy !== id &&
                              !confirm(
                                "允许当前会话及子任务自动使用全部已启用工具？包括本机命令、文件修改、联网和 MCP，可访问工作区外的数据。",
                              )
                            )
                              return;
                            patch({ commandPolicy: id, respectApproval: true });
                            P("");
                          }}
                        >
                          <div>
                            {name}
                            <small>{desc}</small>
                          </div>
                          {policy === id && "✓"}
                        </button>
                      ))}
                      <small>
                        内置搜索和公开网页读取无需审批。更改从下一次发送起生效。选择以上任一策略后，持续运行也将遵循该策略。
                      </small>
                    </div>
                  )}
                </div>
                <button
                  className={"research" + (c.mode === "research" ? " on" : "")}
                  title="深度研究模式"
                  onClick={() => open("research")}
                >
                  <Telescope />
                  <span>
                    {c.mode === "research" ? "深度研究 · 开启" : "深度研究"}
                  </span>
                </button>
                <button title="工具中心" onClick={() => open("tools")}>
                  <SlidersHorizontal />
                  <span>
                    工具{c.tools?.length ? " · " + c.tools.length : ""}
                  </span>
                </button>
                <button title="Harness 设置" onClick={() => open("harness")}>
                  <Workflow />
                  <span>{effortNames[c.effort] || c.effort}</span>
                </button>
                <span className="grow" />
                {p ? (
                  <>
                    <div className="popbtn">
                      <button
                        aria-label="模型与思考程度"
                        className="model"
                        onClick={() =>
                          P(pop === "reason" || pop === "pick" ? "" : "reason")
                        }
                      >
                        <span>{c.model}</span>
                        <b
                          className={
                            mode === "持续运行" ||
                            mode === "深度研究" ||
                            mode === "Ultra"
                              ? "purple"
                              : ""
                          }
                        >
                          {mode}
                        </b>
                      </button>
                      {pop === "reason" && (
                        <ReasonCard
                          {...shared}
                          dismiss={dismissPop}
                          open={(id: string) =>
                            id === "models" ? P("pick") : open(id)
                          }
                        />
                      )}
                      {pop === "pick" && (
                        <div className="pop quick pick">
                          <div className="popTitle">
                            <small>选择模型</small>
                            <button
                              aria-label="关闭模型菜单"
                              onClick={dismissPop}
                            >
                              <X size={16} />
                            </button>
                          </div>
                          {db.providers.map((v) => (
                            <div key={v.id}>
                              <small>{v.name}</small>
                              {v.models.map((m: string) => {
                                const info = lookupModel(m);
                                return (
                                  <button
                                    key={m}
                                    onClick={() => {
                                      if (
                                        v.id !== p.id &&
                                        runs.length &&
                                        !confirm(
                                          "后续请求会向新提供商发送当前会话文字历史。继续？",
                                        )
                                      )
                                        return;
                                      patch(choose(c, v, m));
                                      P("reason");
                                    }}
                                  >
                                    <div>
                                      <span>{m}</span>
                                      {info && (
                                        <small>{modelSummary(info)}</small>
                                      )}
                                    </div>
                                    {v.id === p.id && m === c.model && "✓"}
                                  </button>
                                );
                              })}
                            </div>
                          ))}
                          <button onClick={() => open("models")}>
                            管理模型与连接 ›
                          </button>
                        </div>
                      )}
                    </div>
                    {p.audio && (
                      <button title="录音" onClick={transcribe}>
                        {mic ? <MicOff /> : <Mic />}
                      </button>
                    )}
                  </>
                ) : (
                  <div className="popbtn">
                    <button className="model" onClick={() => open("models")}>
                      <span>连接模型</span>
                      <b>未配置</b>
                    </button>
                  </div>
                )}
                {live ? (
                  <button
                    title="停止生成"
                    aria-label="停止生成"
                    className="send"
                    onClick={() => control(live, "stop")}
                  >
                    <Square fill="currentColor" size={15} />
                  </button>
                ) : (
                  <button
                    title="发送 · Enter（Shift + Enter 换行）"
                    aria-label="发送"
                    className="send"
                    disabled={sending || (!draft.trim() && !attachments.length)}
                    onClick={send}
                  >
                    {sending ? (
                      <LoaderCircle className="spin" />
                    ) : (
                      <ArrowUp size={22} />
                    )}
                  </button>
                )}
              </div>
            </div>
            {!runs.length && (
              <div className="starters" aria-label="快捷任务">
                {starters.map(([label, text, Icon], i) => (
                  <button
                    key={label}
                    onClick={() => {
                      if (label === "深度研究") patch(researchPatch(c));
                      change({
                        draft: draft.trim()
                          ? draft.trimEnd() + "\n" + text
                          : text,
                      });
                      box.current?.focus();
                      if (label === "分析文件") file.current?.click();
                    }}
                  >
                    <Icon size={18} />
                    <span>
                      {label}
                      <small>
                        {
                          [
                            "提取要点与依据",
                            "实现功能并测试",
                            "比较观点与来源",
                            "拆分目标与步骤",
                            "持续检索、交叉验证并交付报告",
                          ][i]
                        }
                      </small>
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
        <footer>
          <span className={"dot " + (online && p ? "" : "amber")} />
          {p
            ? p.name +
              " · 工作区 " +
              ws.name +
              " · " +
              (online ? "已连接" : "连接中")
            : "尚未配置模型连接"}
          {last &&
            " · " +
              (last.usage.input + last.usage.output).toLocaleString() +
              " tokens · 上一任务"}
        </footer>
      </main>
      {right && (
        <Inspector db={db} r={selected} close={() => R(false)} open={open} />
      )}
      <Dialog.Root
        open={!!modal}
        onOpenChange={(v) => {
          if (!v) open("");
        }}
      >
        <Dialog.Portal>
          <Dialog.Overlay className="veil" />
          <Dialog.Content
            aria-describedby={undefined}
            className={
              "dialog" +
              (page ? " settingsPage" : "") +
              (modal === "progress" ? " progressDialog" : "")
            }
          >
            {page && (
              <nav aria-label="设置导航">
                <Dialog.Close className="backChat">
                  <ArrowLeft size={17} />
                  返回对话
                </Dialog.Close>
                <div className="navLinks">
                  {pages.map(([id, Icon]) => (
                    <button
                      key={id}
                      className={id === section ? "active" : ""}
                      aria-label={titles[id]}
                      aria-current={id === section ? "page" : undefined}
                      onClick={() => open(id)}
                    >
                      <Icon size={17} />
                      <span>{titles[id]}</span>
                      <span className="mobileNav">
                        {
                          (
                            {
                              models: "模型",
                              tools: "工具",
                              harness: "编排",
                              agents: "智能体",
                              workspaces: "工作区",
                            } as Obj
                          )[id]
                        }
                      </span>
                    </button>
                  ))}
                </div>
              </nav>
            )}
            <div className="bar heading">
              <div>
                <Dialog.Title>{titles[page ? section : modal]}</Dialog.Title>
                {page && <small>{page[2]}</small>}
              </div>
              <span className="grow" />
              <Dialog.Close aria-label="关闭对话框">
                <X />
              </Dialog.Close>
            </div>
            <div className="inside" key={page ? modal : "compact"}>
              {modal === "models" && <Models {...shared} />}
              {(modal === "harness" ||
                modal === "budget" ||
                modal === "controller") && (
                <Harness
                  {...shared}
                  initial={
                    modal === "budget"
                      ? "预算"
                      : modal === "controller"
                        ? "控制器"
                        : "运行"
                  }
                />
              )}
              {["tools", "skills", "mcp"].includes(modal) && (
                <Tools
                  {...shared}
                  initial={
                    modal === "skills"
                      ? "Skills"
                      : modal === "mcp"
                        ? "MCP"
                        : "工具"
                  }
                />
              )}
              {modal === "agents" && <Agents {...shared} />}
              {modal === "workspaces" && <Workspaces {...shared} />}
              {modal === "persistent" && <Persistent {...shared} />}
              {modal === "research" && <Research {...shared} />}
              {modal === "progress" && <ProgressView runs={runs} />}
              {modal === "search" && (
                <>
                  <input
                    className="search"
                    placeholder="搜索标题和消息…"
                    value={find}
                    onChange={(e) => F(e.target.value)}
                  />
                  {all
                    .filter((x) =>
                      [
                        x.title,
                        ...db.runs
                          .filter((r) => r.sid === x.id)
                          .map((r) => r.text + " " + r.answer),
                      ]
                        .join(" ")
                        .toLowerCase()
                        .includes(find.toLowerCase()),
                    )
                    .map((s) => sessionButton(s, "search"))}
                </>
              )}
              {modal === "memory" && (
                <>
                  <p>记忆会随当前会话发送给所选模型。</p>
                  <textarea
                    value={v.memory || ""}
                    onChange={(e) => change({ memory: e.target.value })}
                  />
                </>
              )}
            </div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
      {editSession && (
        <SessionEdit
          session={editSession.s}
          action={editSession.action}
          count={db.runs.filter((x) => x.sid === editSession.s.id).length}
          close={() => edit(null)}
          submit={(name) => mutate(editSession.s, editSession.action, name)}
        />
      )}
      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <QueryClientProvider client={client}>
    <App />
  </QueryClientProvider>,
);
