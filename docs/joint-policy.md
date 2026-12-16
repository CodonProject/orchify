# JointPolicy 使用说明

JointPolicy 是 Session 的可选控制器。入口为 HarnessOptions.joint。未设置时保持原有策略。需要在模型支持思考切换时使用 thinking="auto"。显式 enabled 或 disabled 保留用户指定的模式。命名档位继续限制额外修正次数，self_verify 独立控制。

```python
from orchify.harness import (
    Session, HarnessOptions, JointPolicy, ReasoningBudget,
    VerificationResult, TaskSpec,
)

def verify(ctx):
    try:
        value = int(ctx.result.answer)
    except ValueError:
        return VerificationResult.failed(issue="format", feedback="Only an integer.")
    if value == sum(range(1, 10)):
        return VerificationResult.passed()
    return VerificationResult.failed(issue="calculation", feedback="Recompute the sum.")

opts = HarnessOptions(
    requests=3, budget=ReasoningBudget(4608, 384),
    joint=JointPolicy(provider="my-provider", calibration_basis="remaining"),
    prompt="adaptive", context="adaptive", stable_prefix=True,
)
with Session(".", permission="read_only", max_tool_calls=0, max_steps=3,
             thinking="auto", harness_effort="medium", harness_options=opts,
             self_verify=False, verifier=verify) as session:
    result = session.ask(TaskSpec("Sum 1 2 3 4 5 6 7 8 9. Return one integer."),
                         max_tokens=1536)
    print(result.answer, result.effort_trace["joint"])
```

## 运行机制

| 开关 | 行为 |
|---|---|
| predict | 仅依据任务公开信息计数。可分解、至少两项约束、至少八段数字、计算或优化词汇，命中至少两项时建议首轮思考。 |
| classify | 根据验证器 issue 选择修复动作。format 调整格式，calculation 重新计算，content 和 constraint 复查推理，evidence 复核证据，tool 重新检查可用工具，context 复查原始约束。不会自动重放工具。 |
| incremental | 仅对当前请求省略本轮已过时的纯文本候选，保留最新稿、原始任务、历史与工具消息。使用短反馈，无损保留存储的原会话。 |
| cache_aware | 将最近请求报告的缓存读量按 75% 抵扣估算的下一次输入开销，缺失按没有折扣估计。该比例是决策假设，未对账单定价。 |
| calibrate | 按供应商标识、模型、思考开关匹配历史记录，结合本轮报告的超额比收紧后续请求。每轮状态独立。 |
| stop | 当预估修复收益乘以 tokens_per_fix 低于边际用量时停止，原因记为 low_expected_gain。优先遵守上层预算、验证终止和步骤上限。 |

各字段默认 True。关闭单项时仍保留底层 Session 行为。例如关闭 classify 后仍可由原有 route_verification 决定通用反馈。启用 JointPolicy 时模型思考的自动调整由该组件负责。需要可靠的外部验证器才能区分错误类型。tool 和 context 是可恢复的候选验证分类，传输中断、权限拒绝与硬窗口溢出仍按原有安全边界处理。

## 校准和限制

用 `ProviderCalibration.fit(provider, model, enabled, samples)` 构建配置，将多个结果组成 tuple 传入 JointPolicy 的 profiles。samples 为同一通道的 (请求输出上限, 供应商报告输出) 二元组。至少 4 条才应用历史系数。系数为不小于 1 的最近秩第 90 百分位比值。本轮观察到更严重的超额时取更高值。provider 是由应用指定的标识，切换服务商时需匹配更新。

request 用本次上限除以系数。remaining 用剩余额度除以系数，再限制在本次上限以内。自动模式校准后低于 min_thinking_tokens 会回退到关闭思考。服务商可能仍报告超额，客户端不能撤回已经发生的用量。

收益分值为可解释启发式，格式 0.8、计算 0.55、证据 0.45、工具 0.4、上下文 0.35，其余 0.5。连续同类错误每次减半。上一轮输出按至少 128 估算。tokens_per_fix 默认 12000。尚未通过业务收益或价格拟合。轨迹中 predict、allocate、settle、repair、delta 可用于审计。

[配对实验](../research/bats/six_run/RESULTS.md) · [实现](../orchify/harness/joint.py) · [测试](../tests/test_joint.py)
