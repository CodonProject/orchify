import { researchPatch } from "./core";
import { lookupModel, modelSummary } from "./modelCatalog";

export function Research({ p, c, patch, open, close }: any) {
  const active = c.mode === "research";
  const info = lookupModel(c.model);
  if (!p?.tools) {
    return (
      <>
        <p>
          当前模型连接未启用工具能力。启用工具后，深度研究模式才能使用搜索和文件工具。
        </p>
        <button onClick={() => open("models")}>打开模型与连接</button>
      </>
    );
  }
  return (
    <>
      <p>
        深度研究模式基于 Harness
        持续调度：Agent 可以自主规划，多轮检索并阅读来源，交叉核对后在需要时保存笔记或报告。
      </p>
      {info && (
        <p>
          当前模型：{info.name} · {modelSummary(info)}
        </p>
      )}
      <p>
        启用后会打开持续运行，并勾选网页搜索、网页读取、文件读写、任务清单、子智能体和报告交付工具；这些工具之后仍可在工具中心关闭。
      </p>
      <p>
        研究会持续进行，直到你手动停止或报告真实阻塞；每轮回复会作为新的卡片呈现并自动进入下一轮，无需手动触发。
      </p>
      <p>
        上下文窗口与单次输出上限按模型目录应用；不设请求、输出总量、时间或费用配额。工具调用不限额，也不占用请求次数。
      </p>
      {active && <p>当前已启用。</p>}
      {active ? (
        <button
          className="primary"
          onClick={() => {
            patch({ mode: "chat", persistent: "off" });
            close();
          }}
        >
          关闭深度研究
        </button>
      ) : (
        <button
          className="primary"
          onClick={() => {
            patch(researchPatch(c));
            close();
          }}
        >
          启用深度研究
        </button>
      )}
    </>
  );
}
