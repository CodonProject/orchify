export type ProgressState = "complete" | "start" | "pending" | "block";
export type ProgressKind = "goal" | "task" | "step";

export type ProgressNode = {
  id: string;
  kind: ProgressKind;
  title: string;
  state: ProgressState;
  evidence: string;
  placeholder?: boolean;
  children: ProgressNode[];
};

type AnyObj = Record<string, any>;

function stateOf(value: unknown): ProgressState {
  return value === "complete" || value === "start" || value === "block"
    ? value
    : "pending";
}

function kindOf(value: unknown): ProgressKind {
  return value === "goal" || value === "step" ? value : "task";
}

const CHECK_RE =
  /^(\s*)(?:[-*]\s+\[([ xX])\]|\d+[.)]\s+(✅|☑|✔|⬜|☐|\[[ xX]\]))\s*(.*)$/;

function parseChecklist(text: string): {
  title: string;
  items: ProgressNode[];
} | null {
  const roots: ProgressNode[] = [];
  const stack: { indent: number; node: ProgressNode }[] = [];
  let title = "";
  let index = 0;
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.replace(/\s+$/, "");
    if (!line.trim()) continue;
    if (!title && /^#{1,6}\s+/.test(line.trim())) {
      title = line.trim().replace(/^#{1,6}\s+/, "").trim();
      continue;
    }
    const match = line.match(CHECK_RE);
    if (match) {
      const indent = match[1].length;
      const mark = String(match[2] || match[3] || "").trim().toLowerCase();
      const checked = match[2]
        ? mark === "x"
        : ["✅", "☑", "✔", "[x]"].includes(mark);
      const node: ProgressNode = {
        id: "plan-" + ++index,
        kind: "task",
        title: match[4].trim(),
        state: checked ? "complete" : "pending",
        evidence: "",
        children: [],
      };
      while (stack.length && stack[stack.length - 1].indent >= indent) {
        stack.pop();
      }
      if (stack.length) {
        stack[stack.length - 1].node.children.push(node);
      } else {
        roots.push(node);
      }
      stack.push({ indent, node });
      continue;
    }
    if (stack.length && /^\s+/.test(line)) {
      const node = stack[stack.length - 1].node;
      const detail = line.trim().replace(/^[-*]\s+/, "");
      node.evidence =
        (node.evidence ? node.evidence + "\n" : "") + detail;
    }
  }
  if (!roots.length) return null;
  const setKinds = (nodes: ProgressNode[], level: number) => {
    for (const node of nodes) {
      node.kind = level === 0 ? "task" : "step";
      setKinds(node.children, level + 1);
    }
  };
  setKinds(roots, 0);
  return { title: title || "研究步骤", items: roots };
}

/** Latest set_plan Markdown checklist in a run, if any. */
export function latestPlan(
  events: AnyObj[],
): { title: string; items: ProgressNode[] } | null {
  for (let i = (events || []).length - 1; i >= 0; i--) {
    const e = events[i];
    if (e.type !== "plan" || e.params) continue;
    const parsed = parseChecklist(e.text || "");
    if (parsed) return parsed;
  }
  return null;
}

function hasOpen(node: ProgressNode): boolean {
  return node.state !== "complete" || node.children.some(hasOpen);
}

/** Build a goal/task/step tree from manage_work plus the latest checklist plan. */
export function buildProgressTree(run: AnyObj): ProgressNode[] {
  const nodes = new Map<string, ProgressNode>();
  const parents = new Map<string, string>();
  for (const w of Array.isArray(run?.work) ? run.work : []) {
    const id = String(w.id ?? "");
    if (!id) continue;
    nodes.set(id, {
      id,
      kind: kindOf(w.kind),
      title: String(w.title || ""),
      state: stateOf(w.state),
      evidence: String(w.evidence || ""),
      children: [],
    });
    parents.set(id, String(w.parent || ""));
  }
  const roots: ProgressNode[] = [];
  for (const node of nodes.values()) {
    const parent = nodes.get(parents.get(node.id) || "");
    if (parent) parent.children.push(node);
    else roots.push(node);
  }
  const plan = latestPlan(run?.events || []);
  if (plan) {
    const group: ProgressNode = {
      id: "plan",
      kind: "task",
      title: plan.title,
      state: plan.items.some((i) => i.state !== "complete")
        ? "start"
        : "complete",
      evidence: "来自最新计划清单",
      children: plan.items,
    };
    if (roots.length === 1) roots[0].children.push(group);
    else roots.push(group);
  }
  if (!roots.length) return [];
  for (const root of roots) {
    if (!hasOpen(root)) {
      root.children.push({
        id: root.id + "-planned",
        kind: "step",
        title: "待规划 · 下一阶段",
        state: "pending",
        evidence: "尚未规划",
        placeholder: true,
        children: [],
      });
    }
  }
  return roots;
}
