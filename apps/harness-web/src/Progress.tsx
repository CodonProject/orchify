import { useEffect, useRef, useState } from "react";
import { Check, CircleAlert, CircleDashed, LoaderCircle } from "lucide-react";
import type { Obj } from "./core";
import {
  buildProgressTree,
  type ProgressNode,
  type ProgressState,
} from "./progressTree";

const kindNames: Record<string, string> = {
  goal: "目标",
  task: "任务",
  step: "步骤",
};
const stateNames: Record<ProgressState, string> = {
  complete: "已完成",
  start: "进行中",
  pending: "待规划",
  block: "已阻塞",
};

function StateIcon({ state }: { state: ProgressState }) {
  if (state === "complete") return <Check size={15} />;
  if (state === "start") return <LoaderCircle className="spin" size={15} />;
  if (state === "block") return <CircleAlert size={15} />;
  return <CircleDashed size={15} />;
}

function TreeNode({
  node,
  parentId,
  selected,
  onSelect,
}: {
  node: ProgressNode;
  parentId: string;
  selected: string;
  onSelect: (node: ProgressNode) => void;
}) {
  return (
    <div className={"techBranch " + node.state}>
      <button
        className={
          "techNode " +
          node.state +
          " " +
          node.kind +
          (selected === node.id ? " selected" : "") +
          (node.placeholder ? " placeholder" : "")
        }
        data-tech-node={node.id}
        data-tech-parent={parentId}
        onClick={() => onSelect(node)}
        title={node.title}
      >
        <span className="techGlyph">
          <StateIcon state={node.state} />
        </span>
        <span className="techLabel">
          <small>{kindNames[node.kind] || node.kind}</small>
          <b>{node.title}</b>
          <em>{stateNames[node.state] || node.state}</em>
        </span>
      </button>
      {node.children.length > 0 && (
        <div className="techChildren">
          {node.children.map((child) => (
            <TreeNode
              key={child.id}
              node={child}
              parentId={node.id}
              selected={selected}
              onSelect={onSelect}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function flatten(nodes: ProgressNode[]): ProgressNode[] {
  return nodes.flatMap((node) => [node, ...flatten(node.children)]);
}

type Edge = { d: string; state: ProgressState };

export function ProgressView({ runs }: { runs: Obj[] }) {
  const candidates = runs.filter((run) => buildProgressTree(run).length > 0);
  const [picked, setPicked] = useState("");
  const [selected, setSelected] = useState<ProgressNode | null>(null);
  const treeRef = useRef<HTMLDivElement>(null);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [box, setBox] = useState({ w: 0, h: 0 });
  const run =
    candidates.find((x) => x.id === picked) || candidates[candidates.length - 1];

  useEffect(() => {
    const tree = treeRef.current;
    if (!tree) return;
    let frame = 0;
    const measure = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const base = tree.getBoundingClientRect();
        const nodes = new Map<
          string,
          { x: number; y: number; w: number; h: number; state: string }
        >();
        const elements = tree.querySelectorAll<HTMLElement>("[data-tech-node]");
        for (const el of elements) {
          const r = el.getBoundingClientRect();
          const state =
            (el.className.match(/\b(complete|start|pending|block)\b/) || [])[1] ||
            "pending";
          nodes.set(el.dataset.techNode || "", {
            x: r.left - base.left,
            y: r.top - base.top,
            w: r.width,
            h: r.height,
            state,
          });
        }
        const next: Edge[] = [];
        for (const el of elements) {
          const child = nodes.get(el.dataset.techNode || "");
          const parent = nodes.get(el.dataset.techParent || "");
          if (!child || !parent) continue;
          const x1 = parent.x + parent.w;
          const y1 = parent.y + parent.h / 2;
          const mid = x1 + 22;
          const y2 = child.y + child.h / 2;
          const x2 = child.x;
          next.push({
            d: `M ${x1} ${y1} H ${mid} V ${y2} H ${x2}`,
            state: child.state as ProgressState,
          });
        }
        const w = Math.max(
          tree.scrollWidth,
          ...next.map((edge) => {
            const nums = edge.d.match(/[\d.]+/g) || [];
            return Math.max(...nums.map(Number), 0);
          }),
        );
        const h = tree.scrollHeight;
        setBox((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
        setEdges((prev) =>
          prev.map((e) => e.d + e.state).join("|") ===
          next.map((e) => e.d + e.state).join("|")
            ? prev
            : next,
        );
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(tree);
    window.addEventListener("resize", measure);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [run]);

  if (!run) {
    return (
      <p>
        还没有任务进度。任务开始后，Agent 会用 manage_work 和计划清单记录目标、进行中的步骤和待规划内容。
      </p>
    );
  }
  const roots = buildProgressTree(run);
  const all = flatten(roots);
  const real = all.filter((node) => !node.placeholder);
  const counts: Record<ProgressState, number> = {
    complete: 0,
    start: 0,
    pending: 0,
    block: 0,
  };
  for (const node of real) counts[node.state] += 1;
  const total = real.length;
  const pct = total ? Math.round((100 * counts.complete) / total) : 0;
  return (
    <>
      <p className="progressIntro">
        已有进度与待规划内容以进度树呈现：实线节点为已规划或已完成，虚线节点为尚未开始的待规划项。
      </p>
      {candidates.length > 1 && (
        <label className="progressPicker">
          运行
          <select
            value={run.id}
            onChange={(e) => {
              setPicked(e.target.value);
              setSelected(null);
            }}
          >
            {[...candidates].reverse().map((x) => (
              <option key={x.id} value={x.id}>
                {new Date(x.created).toLocaleString()} ·{" "}
                {String(x.text || "").slice(0, 26)}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="progressSummary">
        <div className="progressBar" aria-hidden="true">
          <i style={{ width: pct + "%" }} />
        </div>
        <span className="progressCount">
          {counts.complete} / {total} 已完成
        </span>
      </div>
      <div className="progressLegend">
        {(["complete", "start", "pending", "block"] as ProgressState[]).map(
          (state) => (
            <span key={state} className={state}>
              <i />
              {stateNames[state]} {counts[state]}
            </span>
          ),
        )}
      </div>
      <div className="techScroll">
        <div className="techTree" ref={treeRef}>
          <svg
            className="techEdges"
            width={box.w}
            height={box.h}
            aria-hidden="true"
          >
            {edges.map((edge, i) => (
              <path
                key={i}
                className={"techEdge " + edge.state}
                d={edge.d}
              />
            ))}
          </svg>
          {roots.map((node) => (
            <TreeNode
              key={node.id}
              node={node}
              parentId=""
              selected={selected?.id || ""}
              onSelect={setSelected}
            />
          ))}
        </div>
      </div>
      {selected && (
        <div className="progressDetail">
          <small>
            {kindNames[selected.kind]} · {stateNames[selected.state]}
            {selected.placeholder ? " · 占位" : ""}
          </small>
          <b>{selected.title}</b>
          <p>{selected.evidence || "暂无补充说明。"}</p>
        </div>
      )}
      <p className="progressHint">
        进度来自 manage_work 任务树和最新计划清单；Agent
        提前写下的步骤会显示为「待规划」。
      </p>
    </>
  );
}
