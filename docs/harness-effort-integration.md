# 通用 Harness Effort 集成说明

## 使用方法

```python
from orchify.harness import HarnessOptions, ReasoningBudget, Session, Skill, TaskSpec

options = HarnessOptions(
    budget=ReasoningBudget(output_tokens=2600, answer_reserve=384),
    requests=7, prompt="adaptive", stable_prefix=True, context="adaptive",
    tools="adaptive", catalog_min=30, required_tools=("read_file",),
    review_tools=True,
    skills=(Skill("sources", "evidence", "Preserve source filenames."),),
)
with Session(".", permission="read_only", harness_effort="adaptive",
             harness_options=options, self_verify=True,
             max_steps=7, max_tool_calls=2) as session:
    task = TaskSpec("Read README.md and summarize it with a source filename.",
                    metadata={"family": "evidence"})
    result = session.ask(task, max_tokens=512)
    print(result.answer, result.effort_trace["actions"])
    print(result.effort_trace["ledger"]["requests"])
```

每次 ask 重新建账。单次传入 HarnessOptions 会整体替换会话配置。未设置 effort 和 options 的旧调用沿用原路径。off 关闭命名档位的额外规划和纠错，单独指定的组件和 self_verify 仍可用。要做纯基线可使用未配置这些选项的新会话。模型 thinking 与命名档位独立。自定义 EffortPolicy 仍支持显式改变模型推理策略。

## 组件与边界

| 范围 | 行为 | 主要代码 |
|---|---|---|
| M1–M2 停止和验证 | 外部验证通过即停止。处理待定、终止、重复失败和有限重试。格式、内容和缺证据由应用验证器标注 | effort.py、control.py |
| M3 预算 | 同一 ask 统计请求尝试、模型输出、工具名额和外层步数。规划、目录和工具复核预留作答额度。复核取消不执行原提议 | ledger.py、agent.py |
| M4–M6 路由、规划和控制 | adaptive 按可分解性、约束和验收条数选初始级别。失败后逐级升至 high，仍受硬上限约束。匹配的能力记录可抑制初始拆解。只在新任务重新定级 | effort.py、orchestration.py |
| M7–M8 提示与缓存 | 按修复类型选择格式提示或证据检查。稳定排列工具定义，记录工具哈希、缓存读写和字段覆盖。实际命中由供应商决定 | request_policy.py、ledger.py |
| M9 上下文 | Session 压缩插件统一执行。fixed 提前留出空间，adaptive 参考增长与缓存读数。可按 record_tool 投影已知结构的版本记录，保留工具消息角色。禁用插件时显式窗口策略只做超限检查 | compaction.py、records.py |
| M10 工具 | 先按可用工具和匹配的 ToolProfile 筛选。adaptive 在集合足够大且预测能节约输入时请求目录。progressive 也受目录大小和预算约束。选择失败回退到当前可用集合，缺少指定依赖时不提供调用。每轮重新校验可见名称，原权限检查仍然有效 | orchestration.py、agent.py |
| 独立复核 | 显式 False 和 True 优先。通过外部验证后直接结束。未验证的答案和执行前工具复核合计最多一次。工具复核需开启 review_tools。KEEP 保留，完整新调用替换，文本取消，空或截断停止。复核是可选操作，不能代替权限审批 | options.py、proposals.py |
| Skills | 应用显式提供可信指令，按任务族加载。无文件扫描、联网下载或脚本执行 | options.py、ledger.py |

Session 的自动复核仅在提供 review_profile 时参与决策。匹配模型、任务族、protocol（answer 或 tool）、request_limit 和 output_limit。未配置的额度对应 None。ReviewBenefit 使用已配对样本的修复数、破坏数和额外开销，StabilityProfile 仅反映分歧，仍供对照实验使用。独立 ProposalHarness 只生成提议，保留原门控 API，使用相同的请求计量类。两次独立 API 调用各有自己的额度。

## 如何核查

- 从 effort_trace 读取 level、active_level、actions、outcomes 和 reason。ledger.entries 按请求开始顺序记录阶段、状态和用量。请求数含预检中止和已接入的传输重试。原生摘要的时间包含在父请求耗时中，不能相加当作墙钟时间。
- 硬额度下跳过独立摘要器，使用插件确定性压缩。无硬额度时原生摘要用量并入会话。外部摘要器内部请求不可见。窗口为估算值，供应商未报告的 token 和第三方内部重试无法凭本地账本还原。缓存未知保留空值。
- 不要把完整 effort_trace 当作匿名数据发布。计划和验证信息可能含任务内容。真实模型验收使用合成数据与临时目录。
- 本地运行 `python -m pytest tests -q`。如需重新做付费联调，使用已授权网关的 GW_KEY 运行 `python -m research.bats.orchestration_smoke`。脚本跳过已有结果。详见[真实会话记录](../research/bats/ORCHESTRATION_RESULTS.md)。

本次验收覆盖功能和预算核对。它没有估计跨任务平均收益，也没有训练在线策略。尚未冻结大规模对照实验的档位或阈值。
