import { create } from "zustand";
import { lookupModel } from "./modelCatalog";
export type Obj = Record<string, any>;
export const agentTools = [
  "present_file",
  "manage_work",
  "spawn_agent",
  "stop_persistent",
];
export const defaults = {
  provider: "",
  model: "",
  workspace: "default",
  mode: "chat",
  effort: "adaptive",
  thinking: "enabled",
  level: "medium",
  review: "off",
  persistent: "off",
  requests: 12,
  tokens: 16000,
  cap: 4096,
  toolLimit: 12,
  window: 32768,
  minutes: 30,
  thinkingBudget: 1024,
  agentToolsVersion: 1,
  tools: ["read_file", "grep", "glob", "set_plan", ...agentTools],
  skills: [],
  mcp: [],
  joint: false,
  loading: "adaptive",
  prompt: "adaptive",
  interval: 5,
};
export const researchTools = [
  "web_search",
  "web_read",
  "read_file",
  "write_file",
  "edit_file",
  "apply_patch",
  "glob",
  "grep",
  "manage_work",
  "set_plan",
  "present_file",
  "spawn_agent",
  "stop_persistent",
  "run_command",
  "start_command",
  "wait_command",
  "command_status",
  "stop_command",
];
export function researchPatch(c: Obj): Obj {
  const patch: Obj = {
    mode: "research",
    persistent: "harness",
    unlimited: true,
    interval: 0,
    tools: [...new Set([...(c.tools || []), ...researchTools])],
  };
  return { ...patch, ...modelLimits(c.model) };
}
/** Context window and single-response cap advertised by the bundled model catalog. */
export function modelLimits(model: string): { window?: number; cap?: number } {
  const info = lookupModel(model);
  if (!info || info.window < 2048) return {};
  const window = Math.min(info.window, 4_000_000);
  const limits: { window?: number; cap?: number } = { window };
  if (info.outputMax) {
    limits.cap = Math.max(64, Math.min(info.outputMax, 200000, window - 1));
  }
  return limits;
}
export function withModelLimits(c: Obj): Obj {
  const limits = modelLimits(c.model);
  return Object.keys(limits).length ? { ...c, ...limits } : c;
}
export const effortNames: Record<string, string> = {
  off: "关闭",
  low: "轻度",
  medium: "标准",
  high: "高",
  adaptive: "自适应",
};
export const labels: Record<string, string> = {
  minimal: "轻度",
  low: "标准",
  medium: "增强",
  high: "High",
  xhigh: "Max",
  ultra: "Ultra",
  auto: "自动",
  enabled: "开启",
  disabled: "关闭",
  none: "无思考",
};
export const toolNames = {
  read_file: "读取文件",
  present_file: "交付工作区文件",
  manage_work: "管理目标、任务与步骤",
  spawn_agent: "创建临时子智能体",
  stop_persistent: "结束持续运行",
  glob: "查找文件",
  grep: "搜索内容",
  write_file: "写入文件",
  edit_file: "编辑与补丁",
  apply_patch: "应用补丁",
  run_command: "终端与测试",
  start_command: "后台运行命令",
  wait_command: "等待命令结果",
  command_status: "查看命令状态",
  stop_command: "停止后台命令",
  git_status: "Git 状态",
  git_diff: "Git 差异",
  web_read: "读取网页",
  web_search: "搜索网络",
  browse_page: "浏览器与截图",
  set_plan: "任务计划",
  delegate: "委派子 Agent",
  ask_human: "询问用户",
  remember: "记录会话记忆",
} as Record<string, string>;
export const statuses: Record<string, string> = {
  queued: "排队中",
  running: "运行中",
  waiting: "等待下一轮",
  approval: "待审批",
  paused: "已暂停",
  stopping: "正在停止",
  done: "已完成",
  blocked: "遇到阻塞",
  limited: "已触及限制",
  interrupted: "已中断",
  stopped: "已停止",
  error: "失败",
};
export const busy = (r?: Obj) =>
  !!r &&
  ["queued", "running", "waiting", "approval", "paused", "stopping"].includes(
    r.state,
  );
export type ReplyRound = {
  key: string;
  text: string;
  events: Obj[];
  thinking: string;
  live?: boolean;
  startedAt?: number;
  endedAt?: number;
};
/** Split one run into its visible reply rounds, one per checkpoint plus the live round. */
export function replyRounds(r: Obj): ReplyRound[] {
  const rounds: ReplyRound[] = [];
  let pending: Obj[] = [];
  let cursor = Number(r.created) || 0;
  const clean = (text: string) =>
    String(text || "")
      .replace(/(?:\s*(?:\[(?:DONE|CONTINUE)\]|我将继续研究下去)\s*)+$/, "")
      .trimEnd();
  for (const e of r.events || []) {
    if (e.type === "checkpoint") {
      const at = Number(e.at) || cursor;
      rounds.push({
        key: e.id,
        text: clean(e.text),
        events: pending,
        thinking: String(e.thinking || ""),
        startedAt: cursor,
        endedAt: at,
      });
      pending = [];
      cursor = at;
    } else {
      pending.push(e);
    }
  }
  if (busy(r)) {
    rounds.push({
      key: "live",
      text: clean(r.partial || ""),
      events: pending,
      thinking: r.round_thinking || (rounds.length ? "" : r.thinking || ""),
      live: true,
      startedAt: cursor,
    });
    return rounds;
  }
  if (!rounds.length) {
    rounds.push({
      key: "final",
      text: clean(r.answer || r.partial || r.checkpoint || ""),
      events: pending,
      thinking: String(r.thinking || ""),
      startedAt: cursor,
      endedAt: Number(r.updated) || cursor,
    });
    return rounds;
  }
  const answer = clean(r.answer);
  if (answer && rounds[rounds.length - 1].text !== answer) {
    rounds.push({
      key: "answer",
      text: answer,
      events: pending,
      thinking: r.round_thinking || "",
      startedAt: cursor,
      endedAt: Number(r.updated) || cursor,
    });
  } else if (pending.length) {
    rounds[rounds.length - 1].events.push(...pending);
  }
  return rounds;
}
export type TraceStep = {
  key: string;
  title: string;
  input: string;
  output: string;
  diff: string;
  running?: boolean;
  error?: boolean;
};
const stepNames: Record<string, string> = {
  read_file: "读取文件",
  write_file: "写入文件",
  edit_file: "编辑文件",
  apply_patch: "应用补丁",
  glob: "查找文件",
  grep: "搜索内容",
  run_command: "运行命令",
  start_command: "启动后台命令",
  wait_command: "等待命令结果",
  command_status: "查看命令状态",
  stop_command: "停止后台命令",
  web_search: "搜索网络",
  web_read: "读取网页",
  browse_page: "打开网页",
  git_status: "查看 Git 状态",
  git_diff: "查看 Git 差异",
  manage_work: "更新任务",
  set_plan: "更新计划",
  present_file: "交付文件",
  spawn_agent: "子智能体",
  delegate: "委派任务",
  ask_human: "询问用户",
  remember: "记录记忆",
  stop_persistent: "结束运行",
};
function clipText(value: unknown, limit: number): string {
  const text = String(value ?? "");
  return text.length > limit ? text.slice(0, limit) + "\n…" : text;
}
function hostOf(url: unknown): string {
  try {
    return new URL(String(url)).hostname.replace(/^www\./, "");
  } catch {
    return clipText(url, 36);
  }
}
function prettyParams(raw: unknown): string {
  const text = String(raw || "").trim();
  if (!text || text === "{}") return "";
  try {
    return clipText(JSON.stringify(JSON.parse(text), null, 2), 4000);
  } catch {
    return clipText(text, 4000);
  }
}
function stepTitle(name: string, raw: string): string {
  let p: any = {};
  try {
    p = JSON.parse(raw || "{}") || {};
  } catch {
    p = {};
  }
  let target = "";
  switch (name) {
    case "web_search":
      target = p.query ? "“" + clipText(p.query, 36) + "”" : "";
      break;
    case "web_read":
    case "browse_page":
      target = p.url ? hostOf(p.url) : "";
      break;
    case "read_file":
    case "write_file":
    case "edit_file":
    case "present_file":
      target = clipText(p.path || "", 48);
      break;
    case "apply_patch": {
      const files = [
        ...String(p.patch || "").matchAll(
          /\*\*\* (?:Add|Update|Delete) File:\s*([^\n]+)/g,
        ),
      ].map((match) => match[1].trim());
      target = files.length > 1 ? files.length + " 个文件" : files[0] || "";
      break;
    }
    case "glob":
    case "grep":
      target = clipText(p.pattern || "", 36);
      break;
    case "run_command":
    case "start_command":
      target = clipText(p.command || "", 44);
      break;
    case "wait_command":
    case "command_status":
    case "stop_command":
      target = clipText(p.process_id || "", 24);
      break;
    case "manage_work":
      target = clipText(p.title || "", 36);
      break;
    case "spawn_agent":
      target = clipText(p.role || "", 24);
      break;
    case "delegate":
      target = clipText(p.task || "", 36);
      break;
    case "ask_human":
      target = clipText(p.question || "", 36);
      break;
    case "remember":
      target = clipText(p.note || "", 36);
      break;
  }
  const label = stepNames[name] || toolNames[name] || name;
  return target ? label + " · " + target : label;
}
/** Pair raw tool/result events into compact, readable trace rows. */
export function traceSteps(events: Obj[]): TraceStep[] {
  const steps: TraceStep[] = [];
  const pending = new Map<string, TraceStep[]>();
  const names = new Map<string, string>();
  for (const e of events || []) {
    if (e.type === "tool") {
      const step: TraceStep = {
        key: e.id,
        title: stepTitle(e.text, e.params || ""),
        input: prettyParams(e.params),
        output: "",
        diff: "",
      };
      steps.push(step);
      names.set(e.id, e.text);
      const queue = pending.get(e.text) || [];
      queue.push(step);
      pending.set(e.text, queue);
    } else if (e.type === "result") {
      const queue = pending.get(e.name || "") || [];
      const step = queue.shift();
      if (step) {
        step.output = clipText(e.text, 6000);
        if (/^(error\b|user denied)/i.test(String(e.text || ""))) {
          step.error = true;
        }
      } else {
        steps.push({
          key: e.id,
          title: stepNames[e.name] || toolNames[e.name] || e.name || "结果",
          input: "",
          output: clipText(e.text, 6000),
          diff: "",
        });
      }
    } else if (e.type === "diff") {
      for (let i = steps.length - 1; i >= 0; i--) {
        const name = names.get(steps[i].key) || "";
        if (
          !steps[i].diff &&
          (name === "write_file" || name === "edit_file")
        ) {
          steps[i].diff = clipText(e.text, 6000);
          break;
        }
      }
    } else if (e.type === "warning") {
      steps.push({
        key: e.id,
        title: clipText(e.text || "提醒", 90),
        input: "",
        output: "",
        diff: "",
        error: true,
      });
    }
  }
  for (const queue of pending.values()) {
    for (const step of queue) step.running = true;
  }
  return steps;
}
export function formatDuration(ms: number): string {
  const total = Math.max(0, Math.round(ms / 1000));
  if (total < 60) return total + "s";
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  if (minutes < 60) {
    return minutes + "m" + (seconds ? seconds + "s" : "");
  }
  const hours = Math.floor(minutes / 60);
  const rest = minutes % 60;
  return hours + "h" + (rest ? rest + "m" : "");
}
export function workspaceOf(db: any, c?: Obj) {
  const list = db?.workspaces || [];
  return (
    list.find((x: Obj) => x.id === (c?.workspace || "default")) ||
    list[0] || {
      id: "default",
      name: "默认工作区",
      path: db?.workspace || "",
      builtin: true,
    }
  );
}
export const key = () => crypto.randomUUID().replaceAll("-", "");
export const toggle = (a: string[], v: string) =>
  a.includes(v) ? a.filter((x) => x !== v) : [...a, v];
export function choose(c: Obj, p: Obj, model = p.model): Obj {
  const info = lookupModel(model);
  const next: Obj = {
    ...c,
    provider: p.id,
    model,
    persistent: "off",
    mode: "chat",
    level:
      info?.defaultEffort && p.levels?.includes(info.defaultEffort)
        ? info.defaultEffort
        : p.levels?.[Math.min(2, p.levels.length - 1)] || "medium",
    thinking:
      p.mode === "none" ? "disabled" : p.mode === "levels" ? "enabled" : "auto",
    joint: false,
    tools: p.tools ? c.tools : [],
    mcp: p.tools ? c.mcp : [],
  };
  return withModelLimits(next);
}
export function conflicts(c: Obj, p: Obj, files: Obj[]) {
  return files.some(
    (f) =>
      (f.mime.startsWith("image") && !p.vision) ||
      (f.mime.startsWith("audio") && (!p.audio || p.protocol !== "chat")),
  );
}
export const ui = create<{
  modal: string;
  toast: string;
  selection: string;
  set: (v: Obj) => void;
}>((set) => ({ modal: "", toast: "", selection: "", set }));
let timer: number;
export function notice(msg: string) {
  ui.setState({ toast: msg });
  clearTimeout(timer);
  timer = window.setTimeout(() => ui.setState({ toast: "" }), 4200);
}
export async function api(path: string, d?: any, method?: string) {
  const file = d instanceof FormData;
  const res = await fetch("/api/" + path, {
    method: method || (d ? "POST" : "GET"),
    headers: {
      "X-Orchify": "web",
      ...(!file ? { "Content-Type": "application/json" } : {}),
    },
    body: file ? d : d ? JSON.stringify(d) : undefined,
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg =
      typeof payload.detail === "string"
        ? payload.detail
        : "请求失败 " + res.status;
    notice(msg);
    throw Error(msg);
  }
  return payload;
}

export const copy = (text: string) =>
  navigator.clipboard.writeText(text).then(() => notice("已复制"));
