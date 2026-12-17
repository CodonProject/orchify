import { create } from "zustand";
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
  run_command: "终端与测试",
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
  return {
    ...c,
    provider: p.id,
    model,
    persistent: "off",
    level: p.levels?.[Math.min(2, p.levels.length - 1)] || "medium",
    thinking:
      p.mode === "none" ? "disabled" : p.mode === "levels" ? "enabled" : "auto",
    joint: false,
    tools: p.tools ? c.tools : [],
    mcp: p.tools ? c.mcp : [],
  };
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
