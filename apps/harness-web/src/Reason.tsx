import { useState, useEffect, useRef } from "react";
import { RotateCcw, ChevronRight, X } from "lucide-react";
import { effortNames, labels, type Obj } from "./core";
import { Slider } from "./Slider";
export function ReasonCard({ p, c, patch, open, dismiss }: any) {
  const [position, move] = useState<number | null>(null);
  const [hold, setHold] = useState(false),
    t = useRef(0);
  const isModel = p.mode === "levels" && p.levels?.length > 0;
  const levels = ["off", "low", "medium", "high", "adaptive"];
  const current = c.effort;
  const title = effortNames[current] || current;
  const thoughts: string[] = isModel
    ? p.levels
    : p.mode === "none"
      ? ["disabled"]
      : p.mode === "switch"
        ? ["disabled", "enabled"]
        : ["disabled", "auto", "enabled"];
  const ti = Math.max(0, thoughts.indexOf(isModel ? c.level : c.thinking));
  const ratio = ti / Math.max(1, thoughts.length - 1);
  const idx = Math.max(0, levels.indexOf(current)),
    pct = (idx / Math.max(1, levels.length - 1)) * 100;
  const persistent = c.persistent !== "off";
  const top = idx === levels.length - 1;
  const thinkTop = thoughts.length > 1 && ti === thoughts.length - 1;
  const displayPct = persistent || hold ? 100 : (position ?? pct);
  const drag = useRef(false),
    armed = useRef(false),
    done = useRef(false);
  function disarm() {
    clearTimeout(t.current);
    armed.current = false;
    setHold(false);
  }
  function stop() {
    move(null);
    drag.current = false;
    disarm();
  }
  useEffect(() => {
    window.addEventListener("blur", stop);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
    return () => {
      clearTimeout(t.current);
      window.removeEventListener("blur", stop);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
    };
  }, []);
  function start() {
    if (armed.current || done.current) return;
    armed.current = true;
    setHold(true);
    t.current = window.setTimeout(complete, 1600);
  }
  function complete() {
    if (!armed.current || !drag.current || done.current) return;
    done.current = true;
    stop();
    patch({ effort: "adaptive", persistent: "harness" });
  }
  function select(i: number) {
    patch({ effort: levels[i], persistent: "off" });
  }
  function slide(e: React.PointerEvent<HTMLInputElement>) {
    if (!drag.current || done.current) return;
    const box = e.currentTarget.getBoundingClientRect();
    const inset = (19 * box.width) / e.currentTarget.offsetWidth;
    const x = (e.clientX - box.left - inset) / (box.width - 2 * inset);
    const target = Math.max(
      0,
      Math.min(levels.length - 1, Math.round(x * (levels.length - 1))),
    );
    if (target !== idx || persistent) select(target);
    move(Math.min(100, Math.max(0, x * 100)));
    if (x >= 0.995) start();
    else disarm();
  }
  return (
    <div
      className={
        "reason pop " +
        (position !== null ? "dragging " : "") +
        (persistent ? "persist " : hold ? "holding " : top ? "ultra " : "")
      }
    >
      <div className="cardhead">
        <button title="关闭" aria-label="关闭思考卡片" onClick={dismiss}>
          <X size={21} />
        </button>
        <div>
          <strong>
            {persistent || hold ? "持续运行" : "Harness · " + title}
          </strong>
          {persistent || hold ? (
            <button className="caption" onClick={() => open("persistent")}>
              {hold ? "继续按住即可启用" : "Harness" + " · 使用额度消耗更快"}
            </button>
          ) : (
            <button className="caption" onClick={() => open("models")}>
              <span title={c.model}>{c.model}</span>
              <ChevronRight size={15} />
            </button>
          )}
        </div>
        <button
          aria-label="恢复默认"
          title="恢复默认设置"
          onClick={() =>
            patch({
              persistent: "off",
              level: isModel
                ? thoughts[Math.min(2, thoughts.length - 1)]
                : c.level,
              effort: "adaptive",
              thinking:
                p.mode === "none"
                  ? "disabled"
                  : p.mode === "levels"
                    ? "enabled"
                    : "auto",
            })
          }
        >
          <RotateCcw size={21} />
        </button>
      </div>
      <div className="trackrow harness">
        <Slider
          label="Harness 强度"
          valueText={persistent ? "持续运行" : title}
          count={levels.length}
          index={idx}
          ratio={displayPct / 100}
          peak={persistent || hold || top}
          onChange={(e) => {
            if (
              !drag.current &&
              !done.current &&
              e.currentTarget.matches(":focus-visible")
            )
              select(+e.target.value);
          }}
          inputProps={{
            onPointerDown: (e) => {
              if (e.button !== 0 || !e.isPrimary) return;
              e.preventDefault();
              e.currentTarget.focus();
              e.currentTarget.setPointerCapture(e.pointerId);
              drag.current = true;
              done.current = false;
              slide(e);
            },
            onLostPointerCapture: stop,
            onPointerMove: slide,
            onPointerUp: stop,
            onPointerCancel: stop,
            onKeyDown: (e) => {
              done.current = false;
              if (e.key === "Escape") stop();
              if (e.key === "ArrowRight" && idx === levels.length - 1) {
                e.preventDefault();
                open("persistent");
              }
            },
          }}
        />
        <button
          className="infty"
          aria-label={persistent ? "关闭持续运行" : "开启持续运行"}
          title="拖动滑块至最右并保持，或点击设置"
          onClick={() =>
            persistent ? patch({ persistent: "off" }) : open("persistent")
          }
        >
          <svg
            width="28"
            height="28"
            viewBox="0 0 30 30"
            fill="none"
            strokeLinecap="round"
            strokeWidth="2"
          >
            <path
              id="infinity-shape"
              d="M15 15 C10 7 3 7 3 15 S10 23 15 15 S27 7 27 15 S20 23 15 15"
              stroke="currentColor"
              pathLength="100"
            />
            {hold && (
              <path
                className="count"
                onAnimationEnd={complete}
                pathLength="100"
                d="M15 15 C10 7 3 7 3 15 S10 23 15 15 S27 7 27 15 S20 23 15 15"
              />
            )}
          </svg>
        </button>
      </div>
      <div className={"thought" + (thinkTop ? " peak" : "")}>
        <div className="axis">
          <span>Thinking effort</span>
          <b>
            {p.mode === "none"
              ? "模型不支持"
              : labels[thoughts[ti]] || thoughts[ti]}
          </b>
        </div>
        <div className="trackrow thoughtTrack">
          <Slider
            label="思考程度"
            valueText={labels[thoughts[ti]] || thoughts[ti]}
            count={thoughts.length}
            index={ti}
            ratio={ratio}
            peak={thinkTop}
            disabled={thoughts.length === 1}
            onChange={(e) => {
              const x = thoughts[+e.target.value];
              patch(
                isModel ? { level: x, thinking: "enabled" } : { thinking: x },
              );
            }}
          />
          <span className="tail" aria-hidden="true" />
        </div>
      </div>
      {p.mode === "budget" && c.thinking === "enabled" && (
        <label>
          思考预算
          <input
            type="number"
            min={1024}
            value={c.thinkingBudget}
            onChange={(e) => patch({ thinkingBudget: +e.target.value })}
          />
        </label>
      )}
    </div>
  );
}
export function Persistent({ p, c, patch, close }: any) {
  const [v, set] = useState<Obj>({
    ...c,
    persistent: "harness",
  });
  return (
    <>
      <p>让任务在后台继续，关闭页面后仍可回来检查。使用额度消耗更快。</p>
      <b>Harness 调度 · 主动探索、验证与交付，完成或遇到阻塞时停止</b>
      <p>
        {v.respectApproval
          ? "持续运行遵循所选工具审批策略。"
          : "持续运行会自动执行已启用工具。可通过输入框旁的审批菜单改为逐次确认。"}
      </p>
      {v.persistent === "harness" && (
        <>
          <label>
            验收标记（可选）
            <input
              value={v.accept || ""}
              onChange={(e) => set({ ...v, accept: e.target.value })}
              placeholder="例如 TESTS_PASSED"
            />
          </label>
          <label>
            轮次间隔（秒）
            <input
              type="number"
              min={1}
              value={v.interval}
              onChange={(e) => set({ ...v, interval: +e.target.value })}
            />
          </label>
        </>
      )}
      {!c.unlimited && (
        <label>
          本地运行时限（分钟）
          <input
            type="number"
            min={1}
            max={1440}
            value={v.minutes}
            onChange={(e) => set({ ...v, minutes: +e.target.value })}
          />
        </label>
      )}
      <p>
        {c.unlimited ? (
          "任务预算不限，按需压缩上下文。"
        ) : (
          <>
            最多 {c.requests} 次请求 · {c.tokens.toLocaleString()} 输出 token。
          </>
        )}
        本地服务需保持运行。
      </p>
      <button
        className="primary"
        onClick={() => {
          patch(v);
          close();
        }}
      >
        启用持续运行
      </button>
    </>
  );
}
