import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Check,
  Plus,
  Trash2,
  Cloud,
  Settings2,
  ArrowLeft,
  Plug,
} from "lucide-react";
import {
  api,
  notice,
  toggle,
  choose,
  toolNames,
  effortNames,
  labels,
  modelLimits,
  workspaceOf,
  type Obj,
} from "./core";
import {
  catalog,
  catalogProviderPatch,
  formatTokens,
  lookupModel,
  modelSummary,
} from "./modelCatalog";
export function Switch({ v, set, title, sub }: any) {
  return (
    <button
      className="row"
      role="switch"
      aria-checked={!!v}
      onClick={() => set(!v)}
    >
      <div>
        {title}
        {sub && <small>{sub}</small>}
      </div>
      <i className={"switch " + (v ? "on" : "")} />
    </button>
  );
}
function Fields({ data, set, fields }: any) {
  return (
    <>
      {Object.entries(fields).map(([k, n]: any) => (
        <label key={k}>
          {n}
          <input
            type="number"
            min="0"
            value={data[k] ?? ""}
            onChange={(e) => set({ [k]: +e.target.value })}
          />
        </label>
      ))}
    </>
  );
}
const protocols: Obj = {
  chat: "OpenAI 兼容 / Ollama / OpenRouter",
  responses: "OpenAI Responses",
  anthropic: "Anthropic Messages",
  gemini: "Google Gemini",
};
const bases: Obj = {
  chat: "https://api.openai.com/v1",
  responses: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com/v1",
  gemini: "https://generativelanguage.googleapis.com",
};
export function Models({ db, c, p, patch, close, manage }: any) {
  const [item, set] = useState<Obj | null>(null),
    [q, search] = useState(""),
    [catQ, setCatQ] = useState(""),
    [loading, busy] = useState(false);
  const info = item ? lookupModel(item.model) : null;
  const catalogRows = catalog
    .filter((x) =>
      (x.name + " " + x.series + " " + x.modelId + " " + x.owner + " " + x.efforts.join(" "))
        .toLowerCase()
        .includes(catQ.trim().toLowerCase()),
    )
    .sort((a, b) => b.released.localeCompare(a.released))
    .slice(0, 24);
  function edit(f: Obj) {
    set((old) => ({ ...old, ...f }));
  }
  async function save() {
    if (!item) return;
    busy(true);
    try {
      const saved = await api("providers", {
        ...item,
        model: item.model.trim(),
        models: item.models.filter(Boolean),
        levels: item.levels.filter(Boolean),
      });
      if (c.provider === saved.id || !item.id) patch(choose(c, saved));
      set(null);
      notice("连接已保存");
    } finally {
      busy(false);
    }
  }
  if (item)
    return (
      <div className="form">
        <button onClick={() => set(null)}>
          <ArrowLeft /> 返回连接
        </button>
        <div className="bar presets">
          {Object.entries({
            OpenAI: ["responses", bases.responses],
            Anthropic: ["anthropic", bases.anthropic],
            Gemini: ["gemini", bases.gemini],
            Ollama: ["chat", "http://127.0.0.1:11434/v1"],
            "LM Studio": ["chat", "http://127.0.0.1:1234/v1"],
            OpenRouter: ["chat", "https://openrouter.ai/api/v1"],
            ModelScope: ["chat", "https://api-inference.modelscope.cn/v1"],
            "llama.cpp": ["chat", "http://127.0.0.1:8080/v1"],
          }).map(([name, [protocol, base]]) => (
            <button
              key={name}
              onClick={() =>
                edit({
                  name,
                  base,
                  protocol,
                  mode: "none",
                  native: false,
                  audio: false,
                  key: "",
                  models: [],
                  model: "",
                })
              }
            >
              {name}
            </button>
          ))}
        </div>
        <label>
          名称
          <input
            value={item.name}
            onChange={(e) => edit({ name: e.target.value })}
            placeholder="例如 本地模型"
          />
        </label>
        <label>
          协议
          <select
            value={item.protocol}
            onChange={(e) =>
              edit({
                protocol: e.target.value,
                base: bases[e.target.value],
                native: false,
                audio: false,
                mode: "none",
              })
            }
          >
            {Object.keys(protocols).map((x) => (
              <option key={x} value={x}>
                {protocols[x]}
              </option>
            ))}
          </select>
        </label>
        <label>
          API 地址
          <input
            value={item.base}
            onChange={(e) => edit({ base: e.target.value })}
          />
        </label>
        <label>
          API 密钥
          <input
            type="password"
            autoComplete="new-password"
            value={item.key || ""}
            onChange={(e) => edit({ key: e.target.value })}
            placeholder={
              item.keyed
                ? "已保存在系统密钥库 · 留空保留"
                : "本地无密钥服务可留空"
            }
          />
        </label>
        {item.keyed && (
          <Switch
            v={item.clearKey}
            set={(v) => edit({ clearKey: v })}
            title="清除已存密钥"
          />
        )}
        <label>
          默认模型
          <input
            value={item.model}
            onChange={(e) => edit({ model: e.target.value })}
            placeholder="填写模型 ID"
          />
        </label>
        {item.model.trim() &&
          (info ? (
            <div className="catalog">
              <div className="bar">
                <b>{info.name}</b>
                <small>
                  {info.owner}
                  {info.released ? " · " + info.released : ""}
                </small>
                <span className="grow" />
                <button
                  onClick={() =>
                    edit(catalogProviderPatch(info, item.protocol))
                  }
                >
                  填入能力
                </button>
              </div>
              <small>
                {info.window
                  ? "上下文 " + info.window.toLocaleString() + " tokens"
                  : "上下文未知"}
                {" · "}
                {info.outputMax
                  ? "最大输出 " + info.outputMax.toLocaleString() + " tokens"
                  : "输出上限未知"}
                {" · "}
                {info.thinking
                  ? "思考" +
                    (info.efforts.length ? "：" + info.efforts.join(" / ") : "")
                  : "无思考参数"}
                {" · 输入：" + info.input.join(" / ")}
              </small>
            </div>
          ) : (
            <small>模型目录中没有匹配项，可手动设置能力。</small>
          ))}
        <button
          disabled={loading || !item.base}
          onClick={async () => {
            busy(true);
            try {
              const names = await api("probe", item);
              edit({ models: names, model: item.model || names[0] });
              notice("已发现 " + names.length + " 个模型");
            } finally {
              busy(false);
            }
          }}
        >
          <Plug />
          测试连接并获取模型
        </button>
        {item.models.length > 0 && (
          <select
            aria-label="从列表选择模型"
            value={item.model}
            onChange={(e) => edit({ model: e.target.value })}
          >
            {item.models.map((m: string) => (
              <option key={m}>{m}</option>
            ))}
          </select>
        )}
        <label>
          其他模型
          <input
            value={item.models.join(",")}
            onChange={(e) =>
              edit({ models: e.target.value.split(",").map((x) => x.trim()) })
            }
            placeholder="逗号分隔，或保存后发现模型"
          />
        </label>
        <details className="catalogBrowse">
          <summary>浏览模型目录（{catalog.length} 个模型）</summary>
          <input
            value={catQ}
            placeholder="搜索名称、型号、厂商"
            onChange={(e) => setCatQ(e.target.value)}
          />
          {catalogRows.map((row, i) => (
            <button
              key={(row.modelId || row.name) + row.released + i}
              className="option"
              onClick={() =>
                edit({
                  model:
                    row.modelId && row.modelId !== "N/A"
                      ? row.modelId
                      : row.name,
                  ...catalogProviderPatch(row, item.protocol),
                })
              }
            >
              <div className="grow">
                {row.name}
                <small>{modelSummary(row)}</small>
              </div>
            </button>
          ))}
        </details>
        <label>
          思考能力
          <select
            value={item.mode}
            onChange={(e) => edit({ mode: e.target.value })}
          >
            <option value="none">无思考参数</option>
            {item.protocol === "chat" && (
              <option value="switch">enable_thinking 开关</option>
            )}
            {["chat", "responses"].includes(item.protocol) && (
              <option value="levels">多档推理</option>
            )}
            {item.protocol === "anthropic" && (
              <option value="budget">Thinking Budget</option>
            )}
          </select>
        </label>
        {item.mode === "levels" && (
          <label>
            支持的档位
            <input
              value={item.levels.join(",")}
              onChange={(e) =>
                edit({ levels: e.target.value.split(",").map((x) => x.trim()) })
              }
            />
          </label>
        )}
        <p>同一连接内的模型共用以下能力。不同能力的模型可分别创建连接。</p>
        {Object.entries({
          vision: "图片理解",
          tools: "工具调用",
          ...(item.protocol === "chat"
            ? { audio: "音频消息（WAV / MP3）" }
            : {}),
        }).map(([k, n]) => (
          <Switch key={k} title={n} set={(v) => edit({ [k]: v })} v={item[k]} />
        ))}
        <Fields
          data={item}
          set={edit}
          fields={{
            priceIn: "输入单价 / 百万 token",
            priceOut: "输出单价 / 百万 token",
          }}
        />
        <div className="bar">
          {item.id && (
            <button
              className="danger"
              onClick={async () => {
                if (confirm("删除此连接及其密钥？")) {
                  await api("data/providers/" + item.id, undefined, "DELETE");
                  set(null);
                }
              }}
            >
              <Trash2 />
              删除
            </button>
          )}
          <button
            className="primary"
            disabled={
              loading ||
              !item.name.trim() ||
              !item.model.trim() ||
              (item.mode === "levels" && !item.levels.some(Boolean))
            }
            onClick={save}
          >
            保存连接
          </button>
        </div>
      </div>
    );
  return (
    <>
      <input
        className="search"
        value={q}
        placeholder="搜索模型或提供商"
        onChange={(e) => search(e.target.value)}
      />
      {db.providers.map((v: Obj) => (
        <section key={v.id}>
          <div className="bar">
            <b>{v.name}</b>
            <span className="grow" />
            {v.id !== "env" && (
              <>
                <button
                  title="发现模型"
                  disabled={loading}
                  onClick={async () => {
                    busy(true);
                    try {
                      const x = await api("discover/" + v.id, {});
                      notice("已连接 · " + x.models.length + " 个模型");
                    } finally {
                      busy(false);
                    }
                  }}
                >
                  <Plug size={16} />
                  发现模型
                </button>
                <button onClick={() => set(v)} aria-label="编辑连接">
                  <Settings2 size={17} />
                </button>
              </>
            )}
          </div>
          {v.models
            .filter((x) => (x + v.name).toLowerCase().includes(q.toLowerCase()))
            .map((m: string) => {
              const info = lookupModel(m);
              return (
                <button
                  key={m}
                  className="option"
                  onClick={() => {
                    if (
                      p?.id !== v.id &&
                      db.runs.some((x) => x.sid === uiSession()) &&
                      !confirm(
                        "切换提供商后，后续请求会包含当前会话的文字历史。继续？",
                      )
                    )
                      return;
                    patch(choose(c, v, m));
                    close();
                  }}
                >
                  <Cloud size={18} />
                  <div className="grow">
                    {m}
                    <small>
                      {v.mode === "none" ? "文本" : "思考"}
                      {v.vision ? " · 视觉" : ""}
                      {v.tools ? " · 工具" : ""}
                      {info?.window
                        ? " · " + formatTokens(info.window) + " 上下文"
                        : ""}
                    </small>
                  </div>
                  {p?.id === v.id && m === c.model && <Check size={18} />}
                </button>
              );
            })}
        </section>
      ))}
      <button
        className="primary"
        onClick={() =>
          set({
            name: "",
            base: bases.chat,
            protocol: "chat",
            model: "",
            models: [],
            mode: "none",
            levels: ["low", "medium", "high"],
            tools: true,
            vision: false,
            native: false,
          })
        }
      >
        <Plus />
        添加提供商
      </button>
    </>
  );
}
const uiSession = () => localStorage.getItem("sid");
export function Harness({ c, patch, p, initial }: any) {
  const [tab, select] = useState(initial || "运行");
  const info = lookupModel(c.model);
  const limits = modelLimits(c.model);
  const persistent = c.persistent === "harness" || c.mode === "research";
  return (
    <>
      <div className="seg">
        {["运行", "控制器", "预算"].map((x) => (
          <button
            key={x}
            className={tab === x ? "sel" : ""}
            onClick={() => select(x)}
          >
            {x}
          </button>
        ))}
      </div>
      {tab === "运行" ? (
        <>
          <h4>编排强度</h4>
          <div className="seg">
            {["off", "low", "medium", "high", "adaptive"].map((x) => (
              <button
                key={x}
                className={c.effort === x ? "sel" : ""}
                onClick={() => patch({ effort: x })}
                aria-pressed={c.effort === x}
              >
                {effortNames[x]}
              </button>
            ))}
          </div>
          <p>控制规划与修正投入，独立于模型推理程度。</p>
          <label>
            自我验证
            <select
              value={c.review}
              onChange={(e) => patch({ review: e.target.value })}
            >
              <option value="off">关闭</option>
              <option value="on">开启</option>
              <option value="auto">自动 · 遵循策略</option>
            </select>
          </label>
          <Switch
            v={c.reviewTools}
            set={(v) => patch({ reviewTools: v })}
            title="执行前复核工具提议"
            sub="需同时启用自我验证"
          />
          {Object.entries({
            prompt: ["minimal", "structured", "protocol", "adaptive"],
            loading: ["full", "progressive", "adaptive"],
          }).map(([k, opts]) => (
            <label key={k}>
              {k === "prompt" ? "提示策略" : "工具加载"}
              <select
                value={c[k]}
                onChange={(e) => patch({ [k]: e.target.value })}
              >
                {opts.map((v) => (
                  <option key={v} value={v}>
                    {(
                      {
                        minimal: "精简",
                        structured: "结构化",
                        protocol: "协议约束",
                        adaptive: "自适应",
                        full: "完整加载",
                        progressive: "渐进加载",
                      } as Obj
                    )[v] || v}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <h4>会话指令</h4>
          <textarea
            value={c.instructions || ""}
            placeholder="补充本次会话的长期要求"
            onChange={(e) => patch({ instructions: e.target.value })}
          />
        </>
      ) : tab === "控制器" ? (
        <>
          <Switch
            title="JointPolicy 联合控制"
            sub="启用后由策略自动分配思考预算"
            v={c.joint}
            set={(v) =>
              patch({
                joint: v,
                thinking: v
                  ? "auto"
                  : p?.mode === "levels"
                    ? "enabled"
                    : "disabled",
              })
            }
          />
          {p?.mode === "none" && (
            <p>当前模型没有思考开关，联合策略暂不生效。</p>
          )}
          {Object.entries({
            predict: "任务复杂度预测",
            classify: "失败分类路由",
            incremental: "增量上下文修复",
            cache_aware: "缓存感知决策",
            calibrate: "供应商预算校准",
            stop: "收益预测停止",
          }).map(([k, n]) => (
            <Switch
              key={k}
              title={n}
              v={c.jointFlags?.[k] ?? true}
              set={(v) => patch({ jointFlags: { ...c.jointFlags, [k]: v } })}
            />
          ))}
          <p>失败修正需要外部验证结果，开放式对话不会假设存在标准答案。</p>
        </>
      ) : (
        <>
          {persistent ? (
            <p>
              持续运行按模型目录上限执行：不设请求、输出总量、时间或费用配额；工具调用不限额，也不占用请求次数。
            </p>
          ) : (
            <Switch
              title="不限任务预算"
              sub="解除请求、输出、费用和时间上限。工具调用始终不限额且不占用请求次数；上下文窗口与单次输出上限按模型目录应用。接近窗口时由模型压缩旧消息，仍会产生费用。"
              v={!!c.unlimited}
              set={(unlimited: boolean) => patch({ unlimited })}
            />
          )}
          <Fields
            data={c}
            set={patch}
            fields={{
              ...(persistent || c.unlimited
                ? {}
                : {
                    requests: "请求次数",
                    tokens: "任务输出 token",
                  }),
              ...(limits.cap ? {} : { cap: "单次输出 token" }),
              ...(limits.window ? {} : { window: "上下文窗口" }),
              ...(persistent || c.unlimited
                ? {}
                : {
                    minutes: "时间上限（分钟）",
                    money: "费用上限 · 0 不限制",
                  }),
            }}
          />
          {(limits.window || limits.cap) && (
            <p>
              模型目录上限：
              {limits.window
                ? "上下文 " + limits.window.toLocaleString()
                : "上下文未知"}
              {" · "}
              {limits.cap
                ? "单次输出 " + limits.cap.toLocaleString()
                : "输出上限未知"}
              （按所选模型自动应用）
            </p>
          )}
          {info && !limits.window && !limits.cap && (
            <p>
              模型目录：
              {info.window
                ? "上下文 " + info.window.toLocaleString()
                : "上下文未知"}
              {" · "}
              {info.outputMax
                ? "最大输出 " + info.outputMax.toLocaleString()
                : "输出上限未知"}
              </p>
            )}
          {persistent && !limits.window && !limits.cap && (
            <p>当前模型未匹配模型目录，上下文窗口与单次输出上限沿用以上数值。</p>
          )}
          {!persistent && (
            <p>费用按提供商设置估算，用量在请求结束后结算，可能超过目标。</p>
          )}
        </>
      )}
    </>
  );
}
export function Tools({ db, c, patch, p, open, initial }: any) {
  const [tab, select] = useState(initial || "工具"),
    [name, N] = useState(""),
    [body, B] = useState("");
  const [filter, findTool] = useState("");
  const [enabledOnly, only] = useState(false);
  const matching = db.toolset.filter(
    (n: string) =>
      (!enabledOnly || c.tools.includes(n)) &&
      (n + " " + toolNames[n])
        .toLowerCase()
        .includes(filter.trim().toLowerCase()),
  );
  const group = tab === "Skills" ? "skills" : "mcp";
  const ws = workspaceOf(db, c);
  return (
    <>
      <div className="seg">
        {["工具", "MCP", "Skills"].map((x) => (
          <button
            key={x}
            className={x === tab ? "sel" : ""}
            onClick={() => select(x)}
          >
            {x}
          </button>
        ))}
      </div>
      {tab === "工具" ? (
        <>
          <p>
            {p?.tools ? (
              <>
                当前工作区 · {ws.name} · {ws.path}{" "}
                <button className="linkbtn" onClick={() => open("workspaces")}>
                  切换 / 新增
                </button>
              </>
            ) : (
              "当前模型未开启工具能力"
            )}
          </p>
          <div className="toolFilters">
            <input
              type="search"
              aria-label="筛选工具"
              placeholder="按名称或工具 ID 搜索"
              value={filter}
              onChange={(e) => findTool(e.target.value)}
            />
            <button
              aria-pressed={enabledOnly}
              onClick={() => only(!enabledOnly)}
            >
              已启用 {c.tools.length}/{db.toolset.length}
            </button>
          </div>
          {!matching.length && (
            <p role="status">
              没有匹配的工具。
              <button
                onClick={() => {
                  only(false);
                  findTool("");
                }}
              >
                清除筛选
              </button>
            </p>
          )}
          {matching.map((n: string) => (
            <Switch
              key={n}
              v={c.tools.includes(n)}
              title={toolNames[n]}
              sub={
                n +
                ([
                  "read_file",
                  "glob",
                  "grep",
                  "git_status",
                  "git_diff",
                  "set_plan",
                  "ask_human",
                  "present_file",
                  "spawn_agent",
                  "stop_persistent",
                  "manage_work",
                  "web_read",
                  "web_search",
                  "wait_command",
                  "command_status",
                  "stop_command",
                ].includes(n)
                  ? n === "ask_human"
                    ? " · 等待回答"
                    : " · 免审批"
                  : (c.persistent === "harness" && !c.respectApproval) ||
                      c.commandPolicy === "full" ||
                      ((n === "run_command" || n === "start_command") &&
                        c.commandPolicy === "all")
                    ? " · 自动放行"
                    : (n === "run_command" || n === "start_command") &&
                        c.commandPolicy === "safe"
                      ? " · 只读白名单"
                      : " · 执行前确认")
              }
              set={() => patch({ tools: toggle(c.tools, n) })}
            />
          ))}
          {c.tools.includes("delegate") && (
            <label>
              委派角色
              <select
                value={c.delegate || ""}
                onChange={(e) => patch({ delegate: e.target.value })}
              >
                <option value="">请先创建并选择子 Agent</option>
                {db.agents.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.name}
                  </option>
                ))}
              </select>
            </label>
          )}
        </>
      ) : (
        <>
          {db[group].map((v) => (
            <div className="bar" key={v.id}>
              <Switch
                title={v.name}
                sub={v.url || v.text.slice(0, 100)}
                v={c[group].includes(v.id)}
                set={() => patch({ [group]: toggle(c[group], v.id) })}
              />
              <button
                onClick={async () => {
                  if (confirm("确认删除？")) {
                    await api(
                      "data/" + group + "/" + v.id,
                      undefined,
                      "DELETE",
                    );
                    patch({ [group]: c[group].filter((x) => x !== v.id) });
                  }
                }}
              >
                <Trash2 />
              </button>
            </div>
          ))}
          <h4>添加 {tab}</h4>
          <input
            value={name}
            placeholder="名称"
            onChange={(e) => N(e.target.value)}
          />
          <textarea
            value={body}
            placeholder={
              group === "mcp" ? "Streamable HTTP 地址" : "仅粘贴可信的技能指令"
            }
            onChange={(e) => B(e.target.value)}
          />
          <button
            className="primary"
            disabled={!name || !body}
            onClick={async () => {
              const v = await api("config/" + group, {
                name,
                [group === "mcp" ? "url" : "text"]: body,
              });
              patch({ [group]: [...c[group], v.id] });
              N("");
              B("");
            }}
          >
            保存并启用
          </button>
        </>
      )}
    </>
  );
}
export function Agents({ db, c, run, open }: any) {
  const [name, N] = useState(""),
    [prompt, P] = useState(""),
    [child, set] = useState<Obj>({
      ...c,
      tools: c.tools.filter((t) => t !== "delegate"),
    }),
    [task, T] = useState("");
  return (
    <>
      <p>
        子任务仅接收分配的指令。工具权限与父任务取交集，共享请求和输出预算。
      </p>
      {run && (
        <textarea
          placeholder="交给子 Agent 的任务"
          value={task}
          onChange={(e) => T(e.target.value)}
        />
      )}
      {db.agents.map((a) => (
        <div key={a.id} className="option">
          <div className="grow">
            <b>{a.name}</b>
            <small>
              {a.config.model} ·{" "}
              {effortNames[a.config.effort] || a.config.effort}
            </small>
          </div>
          {run && (
            <button
              disabled={!task.trim()}
              onClick={async () => {
                await api("child/" + run.id, { agent: a.id, task });
                open("");
                notice("子任务已启动");
              }}
            >
              委派
            </button>
          )}
          <button
            aria-label="删除角色"
            onClick={() => {
              if (confirm("删除角色？"))
                api("data/agents/" + a.id, undefined, "DELETE");
            }}
          >
            <Trash2 size={16} />
          </button>
        </div>
      ))}
      <h4>新建子 Agent</h4>
      <input
        value={name}
        placeholder="角色名称"
        onChange={(e) => N(e.target.value)}
      />
      <textarea
        placeholder="例如：只读审查代码，列出风险和依据"
        value={prompt}
        onChange={(e) => P(e.target.value)}
      />
      <label>
        模型
        <select
          value={JSON.stringify([child.provider, child.model])}
          onChange={(e) => {
            const [id, m] = JSON.parse(e.target.value);
            set(
              choose(
                child,
                db.providers.find((v) => v.id === id),
                m,
              ),
            );
          }}
        >
          {db.providers.flatMap((p) =>
            p.models.map((m) => (
              <option value={JSON.stringify([p.id, m])} key={p.id + m}>
                {p.name} · {m}
              </option>
            )),
          )}
        </select>
      </label>
      <label>
        编排程度
        <select
          value={child.effort}
          onChange={(e) => set({ ...child, effort: e.target.value })}
        >
          {["off", "low", "medium", "high", "adaptive"].map((x) => (
            <option key={x} value={x}>
              {effortNames[x]}
            </option>
          ))}
        </select>
      </label>
      <label>
        思考程度
        <select
          value={child.level}
          onChange={(e) => set({ ...child, level: e.target.value })}
        >
          {db.providers
            .find((v) => v.id === child.provider)
            ?.levels?.map((x) => (
              <option key={x} value={x}>
                {labels[x] || x}
              </option>
            ))}
        </select>
      </label>
      <Fields
        data={child}
        set={(v) => set({ ...child, ...v })}
        fields={{
          requests: "请求额度",
          tokens: "输出额度",
          minutes: "时间上限",
        }}
      />
      {c.tools
        .filter((x) => x !== "delegate")
        .map((n) => (
          <Switch
            key={n}
            title={toolNames[n]}
            v={child.tools.includes(n)}
            set={() => set({ ...child, tools: toggle(child.tools, n) })}
          />
        ))}
      <button
        disabled={!name.trim() || !prompt.trim()}
        className="primary"
        onClick={async () => {
          await api("config/agents", { name, prompt, config: child });
          N("");
          P("");
        }}
      >
        保存角色
      </button>
    </>
  );
}
export function Workspaces({ db, c, patch }: any) {
  const client = useQueryClient();
  const [name, N] = useState("");
  const [path, P] = useState("");
  const [create, C] = useState(true);
  const [busy, B] = useState(false);
  const list = db.workspaces?.length
    ? db.workspaces
    : [
        {
          id: "default",
          name: "默认工作区",
          path: db.workspace,
          builtin: true,
        },
      ];
  const active = c.workspace || "default";
  async function reload() {
    await client.invalidateQueries({ queryKey: ["db"] });
  }
  async function remove(w: Obj) {
    if (
      !confirm(
        "删除工作区记录？目录中的文件不会被删除，关联会话会切回默认工作区。",
      )
    )
      return;
    await api("data/workspaces/" + w.id, undefined, "DELETE");
    if (w.id === active) patch({ workspace: "default" });
    await reload();
    notice("工作区已删除");
  }
  return (
    <>
      <p>
        工具只能访问当前工作区目录。选择本机项目文件夹即可让 Agent
        读取和编辑其中的文件；应用数据与密钥路径始终会被保护。
      </p>
      {list.map((w: Obj) => (
        <div className="wsitem" key={w.id}>
          <button
            className={"option wsrow" + (w.id === active ? " picked" : "")}
            onClick={() => patch({ workspace: w.id })}
          >
            <div className="grow">
              <b>
                {w.name}
                {w.builtin && <small> 内置</small>}
              </b>
              <small>{w.path}</small>
            </div>
            {w.id === active && <Check size={16} />}
          </button>
          {!w.builtin && (
            <button
              className="iconbtn"
              aria-label="删除工作区"
              title="删除工作区"
              onClick={() => remove(w)}
            >
              <Trash2 size={15} />
            </button>
          )}
        </div>
      ))}
      <h4>添加工作区</h4>
      <label>
        名称
        <input
          value={name}
          placeholder="例如：前端项目"
          onChange={(e) => N(e.target.value)}
        />
      </label>
      <label>
        工作区目录
        <input
          value={path}
          placeholder="D:\Projects\my-app"
          onChange={(e) => P(e.target.value)}
        />
      </label>
      <Switch
        v={create}
        set={C}
        title="目录不存在时自动创建"
        sub="仅在本机创建空目录并添加为工作区"
      />
      <button
        className="primary"
        disabled={busy || !name.trim() || !path.trim()}
        onClick={async () => {
          B(true);
          try {
            const w = await api("config/workspaces", {
              name,
              path,
              create,
            });
            await reload();
            patch({ workspace: w.id });
            N("");
            P("");
            notice("已添加并选择工作区");
          } finally {
            B(false);
          }
        }}
      >
        添加并选择
      </button>
    </>
  );
}
