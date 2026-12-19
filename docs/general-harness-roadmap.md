# 通用 Harness 设计路线

**状态**：Draft（P0–P3 核心已实现，P4 未开始；实现进度见 §10.4）  
**日期**：2026-12-15  
**范围**：`orchify` 与 `orchify.harness`  
**定位**：从当前 coding harness 演进为可承载 coding、research 以及后续任务类别的通用 harness；这是设计路线，不是一次性 API 冻结。

> **核心判断**：通用 harness 不是一套更长的 system prompt，也不是一张越来越大的工具表。它是一层稳定的运行时基础设施：把**任务声明、工具/动作、上下文、状态与证据、权限与审批、验证与评测**的契约固定下来，让不同任务通过 profile 和 adapter 接入。

本文综合两类材料：

- 附件《文献总表_标题DOI一句话摘要.md》中的 205 篇 arXiv 与 14 条正式/Zenodo 记录；
- 外部通用 harness / deep research 调研：2606.20683、Agent Harness for LLM Agents: A Survey、Deep Research 综述（2508.12752）、LongCat-DeepResearch（2609.36071）。

附件文献中的受控实验大多在 coding harness 上完成。general harness 的许多判断仍需通过第二个、第三个 profile 的实测验证；本文把这些研究作为设计约束，而不是当成跨领域的现成结论。

---

## 1. 研究给出的边界

### 1.1 Harness 是什么

这里采用较一致的说法：**harness 是模型与外部环境之间的运行时层**，决定模型看到什么、可以采取什么动作、状态放在哪里、规则如何执行、结果如何验证，以及运行如何被评测。

- 2606.20683 把 harness 拆成六项运行时职责：observation、context、control、action、state、verification/governance。
- Agent Harness for LLM Agents: A Survey 用 ETCSLV 概括：execution loop、tool registry、context manager、state store、lifecycle hooks、evaluation interface，并强调 agent 行为是 **model–harness–environment configuration**，不是模型单变量。
- 这些职责并不因领域而改变；改变的是各职责的**任务压力**：时间尺度、验证器强弱、行动可逆性、环境可观测性、干扰与自治程度。

### 1.2 关键证据与设计约束

| 证据 | 关键发现 | 对通用设计的要求 |
| --- | --- | --- |
| HarnessTax、The Scaffold Effect、Agent Harness survey | 固定模型时，harness 对成本的影响常常大于对成功率的影响：HarnessTax 报告约 2.1 倍成本差且成功率无显著差异；Scaffold Effect 中每题求解 token 最多相差约 40 倍。工具定义、系统提示和累积历史都会每轮重发。 | 优化对象必须包括成本与上下文；记录完整配置；不把“多工具/多 agent”当默认进步。 |
| 2606.20683、Agent Harness survey | 运行时职责是通用的，但领域是不同压力组合的实例：软件工程偏 verification-dominant；web/GUI 偏 grounding-dominant；科学发现与研究偏 synthesis-dominant；医疗偏 safety-dominant；具身智能偏 control-dominant。研究任务还面临弱验证器、来源质量、推理一致性和 artifact-centered memory。 | 通用底座 + profile/adapters；不能用领域子类复制 Session 或 run loop；Profile 必须能声明验证、证据、状态和恢复要求。 |
| Trial by Trace、Harness-Bench | 任务“成功”不代表 harness 标准全部满足：Trial by Trace 中 31.1% 的运行在成功同时违反至少一项 harness 标准；Harness-Bench 发现推理与现实工作区状态反复脱节。 | 验证与治理是一等公民；最终结果要区分“模型回答完成”和“任务被验证通过”；观测必须进入合同而非日志装饰。 |
| Governance Decay、ARCBench、The Compaction Cliff、Source-Judged Compaction | 压缩会使治理约束衰减：治理违例可从 0% 升至 30%（个别模型 59%）；约束若在摘要中丢失，违例显著上升；Compaction Cliff 中 Claude Code 的 /compact 规则保留率从一轮后的 53% 降到五轮后的 10%。规则仍留在历史中也不等于模型会遵守。 | 权限和任务约束必须进入系统/任务 pin，并由代码每次强制；不能只存在于 prompt 或摘要里；摘要需来源约束并可审计。 |
| Context Has a Price、Re-Reading Is Not Free | 缓存输入与未缓存输入的成本相差一个数量级；缓存读取可占总 API token 的 94.8%。检索减少读取量，但可能增加总成本。 | 稳定前缀、稳定的工具 schema、延迟检索、压缩阈值与预算是一等设计变量；不要为了“少读”而整段删除仍有用的上下文。 |
| When Context Gets Root、Before the Tool Call、Separation of Duties | 6 款编码 harness 上的多项提权目标全部得手，自动权限审查也未能阻止；宽松策略下的社会工程攻击成功率可达 74.6%，限制策略下 0/879；结构化 intent 授权显著降低攻击成功率。 | 权限、路径范围、命令能力、审批必须由代码强制执行；不解析 shell 来实现安全；审批绑定到具体调用；profile 不能扩权。 |
| Claim Plane、CoAgent | 并发文件系统会带来陈旧读、丢失更新和重复工作；写前声明能提升任务通过率，但静态准入会严重串行化；advisory 声明能以较小开销减少争用。 | 单工作区先用读写锁；跨 agent 写共享前，必须有隔离/声明/验证；多 agent 是后置能力，不是默认形态。 |
| Deep Research 综述、LongCat-DeepResearch | 研究任务有四阶段工作流（规划、问题展开、web 探索、报告生成）。LongCat 作为 multi-agent research harness，在相同基座模型上报告 deep research 基准明显提升。 | research profile 需要 provenance、source/artifact 状态和引用验证，不能只是接一个 web_search；研究型多 agent 编排后置到状态与契约成熟之后。 |

### 1.3 对 Orchify 的直接结论

1. **通用化的瓶颈不是“缺少更多 domain 工具”**，而是缺少 Profile 边界、TaskSpec/Verifier 契约、Artifact/provenance 存储和统一评测记录。
2. **`orchify.harness` 应成为通用 harness 层**，coding 和 research 是一等 profile，而不是并列的 Session 子类。
3. **不能按“coding / research”硬编码分支**，因为压力组合会跨领域重叠；领域名只是选择默认 profile 的入口。
4. **安全规则不能依靠模型记忆**，也不能依赖摘要存活；它们必须由运行时代码每次检查。
5. **通用 harness v1 的验收不看“支持了多少类”，而看**：新增一个 profile 是否无需改通用 Session；任务是否有可核验的完成状态；证据是否可恢复；评测是否可复现。

---

## 2. 设计原则

1. **通用底座，任务适配器**：模型循环、LLM、ToolPolicy、审批、压缩、状态存储留在通用层；领域知识进入 profile 与 adapter。
2. **压力先于领域名**：Profile 声明默认任务压力（验证强弱、环境、可逆性、时间尺度、自治程度）；TaskSpec 可以按任务覆盖。
3. **代码强制，不靠提示词**：权限、路径、任务约束、预算、审批由代码在每次调用前和生效点检查；提示词只是说明。
4. **验证必须有诚实状态**：无 verifier 就是 `unverified`；机械检查不能冒充事实核验；弱验证任务允许人工审查，但必须留下状态与证据。
5. **Artifact 是持久事实，摘要是视图**：摘要决定什么进入当前上下文；artifact 决定以后能否恢复、引用和复查。
6. **缓存友好是架构约束**：在会话内固定 system prompt、工具 schema、工具顺序；动态信息只追加到尾部；压缩和检索要记账。
7. **单向依赖与向后兼容**：`profiles → harness → core`，core 不 import harness；现有 Session/Team/API 默认行为保持，迁移先做薄封装。
8. **按配置度量，不凭感觉优化**：任何 harness 改进都记录模型/provider、profile 版本、工具/权限、上下文策略、预算、验证和成本，报告 model-harness 组合。

---

## 3. 目标架构

### 3.1 分层

```text
Hosts: Python API / CLI / HTTP / Worker
                          │
┌─────────────────────────▼──────────────────────────┐
│              orchify.harness（通用层）             │
│ Session/Task/Team runtime · Profile resolver       │
│ ToolPack/ToolSpec · Permission/Approval             │
│ ContextPolicy · ArtifactStore · Verifier            │
│ SessionResult · EvalRecord · Events                 │
└──────────┬─────────────────────────┬───────────────┘
           │ ProfileBundle           │ RuntimeServices
┌──────────▼───────────┐   ┌─────────▼───────────────┐
│ Coding profile       │   │ Research profile        │
│ FileWorkspace+Shell  │   │ Search/Fetch adapters   │
│ tests verifier       │   │ citation verifier       │
└──────────┬───────────┘   └─────────┬───────────────┘
           └─────────── Adapters ────┘
     FileWorkspace · Shell · HTTP Search/Fetch · MCP · future
                          │  one-way
┌─────────────────────────▼──────────────────────────┐
│ orchify core                                       │
│ Agent loop · LLM interface · Tool/ToolPolicy        │
│ Broker · CompactionPlugin · Event/Checkpoint stores │
│ budgets · model metadata · process helpers          │
└────────────────────────────────────────────────────┘
```

- **Core**：继续只放所有 Agent 用户都受益的通用机制。现有 `CompactionPlugin`、模型 `context_window`、`stop_reason`、进程工具等属于 core 前置能力。
- **通用 harness**：只做与任务域名无关的契约和运行时：profile 解析、Session/Team、TaskSpec、Verifier、ArtifactStore、ToolSpec、权限适配、EvalRecord。
- **Profile**：编码任务或研究任务的约定集合：工具组合、提示词、权限预设、上下文/验证策略、worker 角色、评测 fixture。
- **Adapter**：与外部环境交互的可替换实现：`Workspace`、`Shell`、搜索、抓取、MCP、未来浏览器或数据源。Adapter 是注入的，测试用 fake 实现。

### 3.2 运行时职责的落点

| 运行时职责 | 通用层中的组件 | 现有基础 / 待补 |
| --- | --- | --- |
| Observation / context | Tool 结果、ContextPolicy、TaskSpec pins、CompactionPlugin | CompactionPlugin 已在 core；按 profile 注入 pin 与阈值 |
| Control | Agent run、Session/Task、Team、budgets、stop_reason | 已有；TaskSpec 与验证边界待补 |
| Action | ToolPack / ToolSpec、adapter、PermissionPolicy | Tool 与路径工具已有；通用 capability 元数据待补 |
| State | EventStore、CheckpointStore、ArtifactStore、provenance | 事件/checkpoint 已有；artifact/provenance 待补 |
| Verification / governance | Verifier、策略/审批、代码强制、task constraints | 权限/审批已有；Verifier 与任务验收待补 |
| Evaluation | SessionResult、事件、EvalRecord、评测 fixture | 基础事件与评分已有；harness 配置与验证结果待补 |

### 3.3 模块布局（建议）

```text
orchify/
    workspace.py        # 文件边界、读写锁、原子文件操作与可选权限策略
    permissions.py      # 通用权限引擎：PermissionPolicy / Rule / presets
    patch.py            # 多文件补丁解析与应用
    plugins/
        files.py        # 官方文件工具插件：read/write/edit/apply_patch/glob/grep

orchify/harness/
    profile.py          # Profile, ProfileBundle, RuntimeServices
    task.py             # TaskSpec, VerificationResult, pressure
    verifier.py         # Verifier 协议与结果类型
    artifacts.py        # ArtifactStore, ArtifactRef, Provenance
    toolspec.py         # ToolSpec, ToolPack, ResourceBinding
    session.py          # 通用 Session 生命周期
    team.py             # 通用 Team runtime
    workspace.py        # 兼容垫片：从 orchify.workspace re-export
    patch.py            # 兼容垫片：从 orchify.patch re-export
    shell.py            # 命令 adapter（coding 默认使用）
    permissions.py      # 兼容垫片：从 orchify.permissions re-export
    tools.py            # 兼容 build_tools：run_command + 插件文件工具
    profiles/
        coding.py       # 当前 v1 行为迁入这里
        research.py     # 新 profile
```

`workspace.py` 已提升到核心层 `orchify/workspace.py`（可通过 `from orchify import Workspace` 或 `from orchify.workspace import Workspace` 使用），`harness/workspace.py` 只保留直接从模块路径导入的兼容垫片；`harness` 包顶层不再导出 `Workspace`。文件编辑工具已迁入官方插件 `orchify/plugins/files.py`，`workspace.py` 可选 `permission` / `permission_policy` 选项并在文件操作边界执行拒绝决策。`shell.py`、`prompt.py` 中的具体 coding 组合，在 P0 中迁入或由 `profiles/coding.py` 组合；原有 `Session`、`Team`、`preset_policy` 等 import 路径保留兼容包装。

**明确推迟**：现在不引入一个抽象的“万能 Environment”类。已有两个文件型 profile 共用 `Workspace`；未来遇到浏览器、数据库、实验设备等至少两个非文件环境时，再提取通用 Environment 协议，避免凭空抽象。

---

## 4. 核心契约（示意，非最终签名）

### 4.1 Profile 与 RuntimeServices

```python
@dataclass(frozen=True)
class TaskSpec:
    goal: str
    deliverable: str = ''
    constraints: Tuple[str, ...] = ()
    acceptance: Tuple[str, ...] = ()
    pressure: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

class Profile(Protocol):
    name: str
    version: str

    def bundle(self, services: 'RuntimeServices') -> 'ProfileBundle':
        ...

@dataclass(frozen=True)
class ProfileBundle:
    tools: 'ToolPack'
    prompt: 'PromptSpec'
    permissions: 'PermissionPolicy'
    context: 'ContextPolicy'
    artifacts: 'ArtifactStore'
    verifier: Optional['Verifier'] = None
    workers: Tuple['RoleSpec', ...] = ()
```

- `RuntimeServices` 由 harness 提供给 profile，包含 workspace/state root、LLM、事件 broker、模型能力与上下文窗口、预算、会话 ID 等基础设施。
- Profile 在 `Session` 构造时解析一次；会话运行期间不动态换 profile，避免改变上下文前缀和权限语义。
- 兼容入口：`Session(...)` 默认解析为 `coding` profile；`Session(profile='research', ...)` 选择 research；`profile=` 也可接受 profile 对象。现有构造参数继续映射到 coding profile。

### 4.2 TaskSpec 与 pressure

TaskSpec 不是“多写一段提示词”，而是任务验收的运行时对象。它进入两个地方：

1. 作为 pin 进入上下文（目标、约束、交付物、当前任务状态）；
2. 作为 Verifier 和 SessionResult 的输入。

`pressure` 是 profile 默认值加任务覆盖的组合，建议至少包含：

- `verification`: strong / weak / none（测试是否可闭环）
- `reversibility`: free / costly / irreversible
- `horizon`: short / long
- `environment`: observable / partial / opaque
- `autonomy`: low / high

这些标签用于选择默认策略和 eval 报告字段，不让 harness 按领域名写死行为。

### 4.3 Verifier

```python
@dataclass(frozen=True)
class VerificationResult:
    status: str                    # passed | failed | unknown | unverified
    checks: Tuple['CheckResult', ...] = ()
    evidence: Tuple['ArtifactRef', ...] = ()
    feedback: str = ''
```

- `Verifier.verify(context)` 接收 task、workspace/artifacts、command/observation 服务、运行结果和预算；返回检查项与证据。
- Verifier 可以由 profile 提供，也可以由调用方传入；无 verifier 时 `status='unverified'`，不能默认为通过。
- 验证失败时的修复（repair）循环属于明确配置项；P1 先只报告结果，避免用额外模型调用掩盖失败。

### 4.4 ToolSpec 与资源规范化

```python
@dataclass(frozen=True)
class ToolSpec:
    tool: 'Tool'
    effects: Tuple[str, ...]              # fs.read, fs.write, exec, network.fetch, ...
    resources: Tuple['ResourceBinding', ...] = ()
    approval: str = 'policy'
```

- 通用权限引擎依赖 `ToolSpec`：profile 提供工具后如何提取和规范化资源（路径、URL、命令等），而不是在 `PermissionPolicy` 里用 `if tool_name == 'read_file'` 硬编码。
- 工具调用在裁决前得到规范化的 `ResourceRef`（例如 workspace 相对路径、解析后的真实路径、URL host/path）。
- 同一套 `PermissionPolicy` 可以覆盖内置工具、自定义工具和 MCP 工具；未知或未分类工具默认拒绝。

### 4.5 ArtifactStore

```python
class ArtifactStore(Protocol):
    def put(
        self,
        kind: str,
        data: bytes,
        *,
        name: str = '',
        provenance: Optional['Provenance'] = None,
    ) -> 'ArtifactRef':
        ...

    def get(self, ref: 'ArtifactRef') -> bytes: ...
    def list(self, kind: Optional[str] = None) -> Sequence['ArtifactRef']: ...
```

- `ArtifactRef` 至少有 id、kind、digest、大小、创建时间和可选的 URI；`Provenance` 至少记录来源、时间、产生它的运行/工具、原始 URL（如适用）和内容摘要。
- `Workspace` 是第一个后端（文件与路径边界），research 的 sources/notes/report 也走 artifact 接口。未来可以增加对象存储或数据库后端，但不改变上层工具和恢复语义。
- 上下文里只放 artifact 索引/引用；正文通过确定性工具读取。**摘要决定当下可见性，artifact 决定以后可恢复性。**

### 4.6 SessionResult 与 EvalRecord

当前 `SessionResult` 已有 `answer`、`run_id`、`stop_reason`、`steps`、`usage`、`budget`、`event`、`status`、`error`。通用化后建议增加：

- `task: TaskSpec | None`
- `profile: str`（名称 + 版本）
- `verification: VerificationResult | None`

EvalRecord 是“可比较的运行记录”，不是运行时装饰，字段至少包括：

- 模型/provider/参数；profile 名称/版本/配置；
- 工具列表及 effects；权限策略快照；上下文/压缩策略；
- 预算与限制；停止原因；usage/cost；
- 验证结果（通过/失败/未知/未验证）、验证方式和证据；
- artifact 数量与 provenance 完整度；
- 人工审查结果（如适用）。

---

## 5. 上下文、状态与恢复

### 5.1 四层上下文

| 层 | 内容 | 压缩策略 |
| --- | --- | --- |
| 稳定前缀 | 系统提示、profile 版本、工具 schema、工具顺序 | 不压缩；会话内不变，保证 prompt cache |
| 任务与治理 | TaskSpec、权限摘要、约束、当前任务状态 | pin，永不驱逐；代码仍每次检查 |
| 会话轨迹 | 用户/助手消息、工具调用与结果 | 可压缩；优先省略旧工具输出，再丢旧轮，最后才是摘要 |
| Artifact | 源文档、笔记、补丁、测试日志、报告、数据集 | 不在消息中压缩；按引用读取、可版本化 |

### 5.2 压缩策略

- 复用 core `CompactionPlugin`，由通用层按 profile 注入 pins、阈值和阶段配置；默认只做确定性裁剪（省略旧工具结果、整轮丢弃），LLM 摘要显式开启。
- pin 必须包含：系统/安全规则、权限文本、当前 TaskSpec 的目标与约束、用户明确要求；压缩后仍由代码重新检查权限。
- 保留 tool_call / tool_result 配对与 provider 合法性；写回用反馈通道更新 Agent 历史；每次压缩记录前后 token、裁剪量、阶段、摘要失败和 pin 列表。
- 摘要必须以来源/artifact 为约束；长时期保留的来源事实不能只存在于摘要里。
- 阶段采用“滞回”触发：超过预算才压缩，压缩到 target 以下，避免每步反复重写前缀；压缩后应运行策略回归测试，尤其是多轮压缩后的规则遵守。

### 5.3 缓存、读取与预算

- system prompt、工具 schema、工具顺序保持稳定；不要在一个会话内动态增删工具；确实需要动态工具时把它视为显式的新会话或新前缀版本。
- 压缩和检索都要计入预算；摘要和检索不是“免费”的上下文管理。
- 默认延迟加载 artifact：只把引用/索引放进上下文，让模型通过工具按需读取；研究 profile 的 source registry 也遵循此规则。
- 预算应覆盖 tokens、成本、墙钟时间与压缩/摘要自身的开销；预算耗尽的运行给出明确 `stop_reason`，而不是静默截断。

### 5.4 恢复语义

- Checkpoint 记录完成步骤，包含消息、模型、profile 版本、策略快照和 artifact 引用；不记录“进行中工具的效果”。
- 恢复后不能自动重放有副作用的写入/命令；应由模型重新读取 workspace/artifact 状态，必要时人工确认。
- Artifact 的提交与运行结果分离：写入失败要保留失败状态，不能把不完整文件当成功产物。
- research 的 source registry 与 report 也遵守同样语义：抓取与写入有 provenance，重试不重复计数或丢失来源。

---

## 6. 权限、安全与并发

### 6.1 通用权限模型

- 主体（Session、Team、子 worker）与能力（read/write/exec/network/external）分离；规范资源由 `ToolSpec` 提取。
- 策略组合取最严格规则（deny > ask > allow）；profile 只能收紧通用底线，不能放宽；Team worker 的权限与 Lead 取交集。
- 未知工具默认 deny；额外工具需显式授予；`ask` 在没有 approver 时立即降级为 deny，不挂起、不默认放行。
- 审批是**一次调用**的凭证，绑定 run/step、工具名、规范化参数、路径/cwd/工作区；修改参数需重新申请；不提供“以后这个工具都允许”的宽泛记忆。
- 执行点与决策点都要检查：文件工具在写入/生效时再次验证路径，命令/外部工具在执行时验证能力与资源。

### 6.2 文件、命令与沙箱边界

- 文件工具继续限制在 workspace 根目录；session state 目录对文件工具始终保护；`.git` 等由 coding profile 配置保护；写采用原子替换、路径/锁覆盖整次调用。
- 命令执行是单独的高权能力：默认关闭，开启后等同当前 OS 用户，可越过路径限制与网络边界；**不把路径策略当作命令沙箱**。
- 不通过解析 shell 字符串做安全授权。若未来需要命令白名单，应引入结构化 argv/intent 与明确的工作目录/环境规则，而不是在 `command` 字符串上做正则。
- 进程隔离、超时、kill tree、输出上限、环境变量清理属于可靠性机制，不是安全边界；可信容器/OS 沙箱是另一层。
- 并发：单 Session 一次一个 run；workspace 读并发、写/命令互斥；团队共享写文件时必须有隔离或声明/合并策略，默认先做隔离写与合并，不直接共享可变目录。

### 6.3 不可信输入与外部数据

- 工具结果、网页、文档、MCP 返回都是数据，不是指令；系统显式标注不可信内容；不得因内容中的指令改变权限或 profile。
- research 的 fetch adapter 需要 URL 访问策略：拒绝本地/内网/元数据地址（如不需要），限制大小、超时与重定向，记录来源与抓取时间；抓取内容可带攻击，不能自动执行。
- MCP 与自定义工具在接入时声明 effects；无法分类的工具在默认策略下是 deny/需显式批准，而不是静默继承“工具就代表可信”。
- 审计记录策略版本、决策、命中规则、审批 id、压缩与验证事件；原始敏感参数/内容按策略脱敏。

---

## 7. 验证与评测

### 7.1 验证是任务完成条件，不是模型自评

- Verifier 在 Agent 返回后、Session 返回结果前运行；结果明确写着 `passed / failed / unknown / unverified` 及证据。
- 三类验证手段可组合：
  - **确定性**：测试、构建、退出码、schema、引用完整性；
  - **模型评审**：适用于报告完整性、引用质量等，但要记录为模型判断，不能标成事实验证；
  - **人工审查/审批**：对弱验证、不可逆或高风险结果保留人工关口。
-  Coding 的验证器可运行配置好的测试/构建命令；未配置命令时结果应是 `unverified`，而不是默认通过。
- Research 的自动化验证先做来源/引用完整性和结构检查；**引用存在不等于事实正确**，研究结论需人工/领域审查。
- 修复循环（失败后再次让 Agent 修正）先不默认开启；若开启，需要有界、计入预算并记录每次验证结果。

### 7.2 评测是跨任务比较

- 评测记录模型、profile/版本、工具/权限、上下文策略、预算与验证方式；比较同一模型的不同 harness 配置时固定其余变量。
- 指标至少包括：任务成功率、验证通过率、每成功任务成本/token、墙钟时间、人工审查结果、来源/引用覆盖、失败类型；复现实验保留输入、输出、事件与 artifact 引用。
- 使用现有 `EventStore`、`SessionResult` 和离线 `FakeLLM` 测试基础设施；新增 `EvalRecord` 只是把这些字段规范化，不另起一套 benchmark 平台。
- profile 必须有可离线运行的契约测试；真实网络/搜索只用于可选集成测试，Fake search/fetch 用于确定性测试。

---

## 8. 首批 Profile：coding 与 research

### 8.1 Profile 准入清单

新增 profile 时必须回答：

1. 任务环境是什么，observation/action 通过哪些 adapter 暴露？
2. 工具的能力与资源类型是什么？
3. 哪些约束与规则必须 pin？压缩后如何验证仍被执行？
4. 持久 artifact/来源是什么，provenance 如何记录？
5. 什么算任务完成？Verifier 是什么，哪些只能人工审查？
6. 权限默认是什么？哪些动作需要审批？
7. worker 角色需要什么能力，如何防止提权？
8. 用什么任务集与指标评测，和哪个基线比较？

只改提示词或加几个工具的“领域包”，先用 `instructions`/`extra_tools`/自定义 config，不要急着成为 profile。

### 8.2 Coding profile

- 当前 v1 行为迁入 `profiles/coding.py`：workspace、六个文件/命令工具、system prompt、权限预设、Team read-only worker。
- 保持默认行为与兼容 import；现有测试应原样通过。P0 只做结构抽取，不引入新工具。
- 可选的确定性 verifier：配置测试/构建命令（通过同一个命令执行能力与权限）；没有配置则 `unverified`。
- 后续 M1：隔离写 worker（git worktree/副本）、lead 串行合并、对合并结果重新验证；共享写/claim 更后置。

### 8.3 Research profile（v1，单 Agent 优先）

**目标**：给定一个研究问题，能够检索、保存证据、生成带引用的报告，并让来源与引用可复查；不是复刻 LongCat 的全流程多 agent 系统。

**工具与 adapter**

- `search(query)`：通过注入的 `SearchProvider` 返回结构化结果（标题、URL、日期、片段），记录 adapter 与时间；
- `fetch(source_id/url)`：通过 `FetchProvider` 抓取、抽取正文并保存 artifact；默认禁止/限制内网地址，限制大小与超时；
- Source/note/report artifact 工具（或对 workspace 的受限读写）：`sources/`、`notes/`、`reports/`；对路径的写入仍受既有权限与路径限制。
- 默认不挂 shell、不提供任意代码执行；如果用户显式附加浏览器/代码工具，必须显式授权并记录在权限快照里。

**权限**

- 网络读取作为显式能力；文件写入限 workspace/artifact 区域；session state 与未授权路径不可写；
- 外部抓取默认只读、可审计；需要更广的浏览器/账号权限时走审批或用户显式配置；
- 不可信来源不得改变 profile 或权限；MCP/extra 工具默认 deny，除非显式 allow。

**上下文与状态**

- pin：研究问题、范围/时间窗、来源约束、引用规范、交付物格式；
- 上下文注入来源索引（id/title/date/url）而非全文；正文按需 `fetch/read`，避免一次加载所有来源；
- `sources.jsonl` 记录 source id、URL、抓取时间、内容摘要、digest/artifact 引用；notes 与报告引用 source id；
- 长任务恢复后先恢复 artifact/来源索引；不重放抓取副作用，不依赖历史摘要还原证据。

**验证与评测**

- 机械检查：引用的 source id 存在、来源有元数据、报告必需结构齐全、引用与来源映射可解析、未发现空引用；
- 不把“引用存在”标成“事实正确”；事实/结论质量通过人工或评审模型另行记录；
- 离线测试使用 fake search/fetch 与受控文档语料；评测指标含引用完整性、来源覆盖、每任务成本、人工审查结果；
- 研究报告的最终状态结构化为 `passed / failed / unknown / unverified` 并附证据。

**暂不做**

- 不做多 agent 的分节研究/编辑流程；`Team` 先保持 Lead + read-only worker 的通用能力；
- 不硬编码搜索供应商；不做未经限定的全网抓取；
- 不做“自动证明研究结论正确”。

### 8.4 后续 profile

数据/SQL、浏览器/GUI、运维等只有在具备**新的环境 adapter、独立验证器和评测任务**时才引入。筛选标准是是否改变了压力组合，而不是是否“听起来像另一个领域”。

---

## 9. 多 Agent 路线

- 现有 Team M0 是通用层的基础：Lead Session + 角色化的 read-only Worker，返回结构化结果，具备并发上限、超时、预算与权限上限。Recursive delegation 暂不开放。
- Profile 化后，Team 的角色、worker 工具集、权限上限、预算和 verifier 由 profile 配置；Worker 的权限始终与 team/lead 取交集。
- M1 优先做**隔离写 worker**：
  - coding：git worktree/副本 → 返回 changed_paths/产物 → lead 串行合并 → 重跑验证；
  - research：每个 worker 只写自己的 section artifact/文件 → 确定性装配 → editor 流程；不并发直接写同一个 report。
- 共享可变工作区、跨进程写前声明/claim 协议在多 agent 证据更明确后再做。相关研究显示 claim 能提升正确性但会带来严重串行化；先隔离和可回滚，再考虑共享写的吞吐优化。
- 多 agent 不是默认：每次使用都应记录在评测配置中，验证它是否真的超过单 agent 的质量/成本基线。

---

## 10. 分阶段落地

### 10.1 当前基线

- `orchify.harness` v1 已实现：workspace 边界、六个工具、权限预设/自定义规则、审批接入、Session 生命周期与 checkpoint/resume、CompactionPlugin（权限与当前任务 pinned）、Team M0；离线测试覆盖。
- core 已具备：Agent 循环、Tool/ToolPolicy、审批池、compaction engine、EventStore/CheckpointStore、模型 context window 元数据、停止原因、进程工具。
- 缺口主要是通用契约与第二个 profile，而不是重写运行时。

### 10.2 阶段

| 阶段 | 目标 | 主要交付 | 退出条件 | 规模 |
| --- | --- | --- | --- | --- |
| **P0 Profile 边界** | 让 coding 特化离开通用层，保持行为不变 | `Profile`/`ProfileBundle`、`profiles/coding.py`、Session/Team 注入、兼容 re-export | 现有测试全绿；`session.py` 不再直接依赖 coding 工具/预设；增加第二个假 profile 不需改 Session 也能构造 | S |
| **P1 通用契约** | 任务完成、证据和评测进入运行时 | `TaskSpec`、`Verifier`/`VerificationResult`、`ArtifactStore`/provenance、`ToolSpec` 能力/资源元数据、SessionResult/EvalRecord 扩展 | coding 行为不回归；假 profile 能完成 task→tool→verify→artifact 闭环；无 verifier 明确返回 `unverified`；权限按资源而非工具名判断 | M |
| **P2 Research profile v1** | 验证通用层能承载非 coding 任务 | 单 Agent research：search/fetch provider、source registry、notes/report、citation verifier、离线测试与评测 | Fake search/fetch 端到端通过；来源 provenance 可恢复；默认无 shell；引用检查与人工审查语义清楚；不靠模型自评 | M |
| **P3 编排与 M1** | 在契约上增加可控并行与写隔离 | research 分节/编辑流程、coding worktree 写 worker、隔离合并、claim 试点、profile worker 配置 | 多 agent 相对单 agent 的收益与成本用评测说明；权限与预算上限测试通过；失败可回滚/恢复 | L |
| **P4 生态** | 复用与分发 | profile 注册/版本化、MCP 工具元数据、宿主 UI/CLI、更多 profile 与基准 | 新 profile 无需改 harness；外部工具能力可审计；跨 profile 的评测可比较 | 持续 |

- **P0/P1 不应引入 research 专有分支**；P2 不应为了通过功能测试而绕过 verifier/artifact 合同。
- P0 改动前先冻结兼容 API 列表；所有旧 import、Session 默认参数和示例行为必须保持不变。
- 每个阶段先写失败测试或离线 fixture，再改实现；每个阶段结束更新设计文档的“未决问题”。

### 10.3 明确不做（v1）

- 不按 domain 复制 Session/Team/run loop；
- 不在会话内动态加载/卸载工具定义（破坏缓存前缀与权限审计）；
- 不把本地命令执行声称为 OS 沙箱；
- 不做无隔离的多 agent 共享写；
- 不把研究引用检查包装成“事实已被证明”；
- 不先穷举所有领域的通用本体；用 coding + research 两个 profile 作为泛化验证。

### 10.4 实现进度（2026-12-15）

- **P0 完成**：`Profile`/`ProfileBundle`/`RuntimeServices`、coding profile、Session/Team 的 profile 注入与兼容入口已落地。
- **P1 完成**：`TaskSpec`、`Verifier`/`VerificationResult`、`ArtifactStore`/provenance、`ToolSpec`/`ToolPack`、`SessionResult` 扩展与 `EvalRecord` 已落地，并通过离线契约测试。
- **P2 完成**：research profile v1 已实现 search/fetch provider 注入、`HttpFetchProvider`、source registry、notes/report artifact、机械引用检查与离线测试；默认不暴露 shell。
- **P3 核心完成**：research 分节/编辑流程（`ResearchWorkflow`）与 coding 隔离写 worker（`isolation='copy'`；`isolation='worktree'` 要求 workspace 为 git 仓库根目录）已实现；Team 支持 profile、worker profile、权限上限与预算；Lead 串行合并并在冲突时回滚。
- **证据与可信层（T0–T4）已落地**：`ResultEnvelope` 中的 claims / evidence / verification records / conflicts，`merge_envelopes` 保留分歧不投票；`CompositeVerifier`；Team 的 `WorkerSpec`、`require_worker_verification`、`cancel()`、`envelope`、`eval_record()` 与预算串行化；`trust.py` 的 verifier 校准与风险/成本调度；`ResearchWorkflow` 的 section-note 边界检查。T0 离线评测基线由 `trust_eval.py`（`run_trust_eval`、`run_trust_baseline`、`red_team_cases`）提供；T3 的隔离合并后复验由 `Team(merge_verifier=..., require_merge_verification=True)` 提供。README 的 Result Trust and Evidence 一节记录契约与局限。
- **尚未满足的退出条件**：多 agent 相对单 agent 的真实模型质量/成本评测尚未运行（`trust_eval` 只提供离线合成基线与脚本化 solver）；共享工作区 claim 试点按 §9 暂缓；P4 未开始。离线测试覆盖 `tests/test_harness_contracts.py`、`tests/test_harness_core.py`、`tests/test_harness_session.py`、`tests/test_harness_team.py`、`tests/test_harness_research.py`、`tests/test_harness_p3.py`、`tests/test_harness_trust.py`、`tests/test_harness_trust_more.py`、`tests/test_harness_trust_eval.py` 以及 core 侧 compaction/process/model/stop-reason 测试，当前全量 524 passed。

---

## 11. 风险与待定决策

| 风险 / 决策 | 说明 | 当前建议 |
| --- | --- | --- |
| 过度抽象 | 在只有一个 coding profile 时设计过大接口，会变成新负担 | P0 只做边界抽取；P1 只加被 research/verifier 实际需要的最小契约；有第二个实现再抽象 |
| 假验证 | 机械检查或模型评审被误读成事实核验 | 结果必须带 status + method + evidence；区分 passed 与 unverified；研究结论保留人工审查 |
| 研究抓取安全与成本 | 网页不可信、网络不稳定、抓取成本高 | provider 注入；地址/大小/超时/重定向限制；来源标注；离线 fake + 受控集成测试；记录抓取费用 |
| 上下文与缓存退化 | profile 动态改变工具/提示，压缩策略过激；检索反而更贵 | 固定前缀；工具 schema 会话内不变；延迟读取 artifact；压缩滞回与预算；以 token/cost 评测 |
| Profile 碎片化 | 每个领域一套代码，维护成本上升 | 只做少量内置 profile；通用行为回归通用层；profile 有版本与契约测试 |
| 多 agent 复杂度过早 | 尚无隔离写与验证闭环时，Team 只增加并发和失败模式 | 保持 M0；先做隔离写 M1；用评测证明收益 |
| 搜索/抓取供应商绑定 | 硬编码供应商影响可移植性与测试 | 定义 `SearchProvider`/`FetchProvider` 协议；仓库提供 fake 与可选示例实现；不进入 core |
| TaskSpec 是否强制 | 强制可能破坏现有用法，不强制可能让任务验收缺失 | 保持 `ask(prompt)` 兼容；新代码优先 `TaskSpec` 与 profile 默认；无任务验收时明确 `unverified` |
| profile 注册方式 | 动态入口点方便但增加版本/加载风险 | 先支持内置名与对象注入；入口点/版本化注册放到 P4 |

---

## 12. 参考依据

**通用 harness / research**

- [From Question Answering to Task Completion: A Survey on Agent System and Harness Design (arXiv:2606.20683)](https://arxiv.org/abs/2606.20683)
- [Agent Harness for LLM Agents: A Survey](https://gloriaameng.github.io/Awesome-Agent-Harness/)
- [Deep Research: A Survey of Autonomous Research Agents (arXiv:2508.12752)](https://arxiv.org/abs/2508.12752)
- [LongCat-DeepResearch](https://meituan-longcat.github.io/LongCat-DeepResearch/)（[arXiv:2609.36071](https://arxiv.org/abs/2609.36071)）

**附件文献总表中的相关证据**（截至 2026-12-15 的检索结果）

- [HarnessTax (arXiv:2612.05657)](https://arxiv.org/abs/2612.05657)
- [The Scaffold Effect (arXiv:2607.22585)](https://arxiv.org/abs/2607.22585)
- [Harness-Bench (arXiv:2605.27922)](https://arxiv.org/abs/2605.27922)
- [Trial by Trace (arXiv:2610.32285)](https://arxiv.org/abs/2610.32285)
- [Context Compaction for Long-Horizon LLM Agents: A Survey (Zenodo)](https://doi.org/10.5281/zenodo.23248704)
- [Governance Decay (arXiv:2606.22528)](https://arxiv.org/abs/2606.22528)
- [The Compaction Cliff (arXiv:2608.22752)](https://arxiv.org/abs/2608.22752)
- [ARCBench (arXiv:2611.03223)](https://arxiv.org/abs/2611.03223)
- [Source-Judged Compaction (arXiv:2610.20927)](https://arxiv.org/abs/2610.20927)
- [Context Has a Price (arXiv:2611.22238)](https://arxiv.org/abs/2611.22238)
- [Re-Reading Is Not Free (arXiv:2611.20873)](https://arxiv.org/abs/2611.20873)
- [When Context Gets Root (arXiv:2608.27299)](https://arxiv.org/abs/2608.27299)
- [Before the Tool Call (arXiv:2603.20953)](https://arxiv.org/abs/2603.20953)
- [Separation of Duties (arXiv:2609.38224)](https://arxiv.org/abs/2609.38224)
- [Claim Plane (arXiv:2607.21909)](https://arxiv.org/abs/2607.21909)
- [CoAgent (arXiv:2606.15376)](https://arxiv.org/abs/2606.15376)

> 说明：上述 arXiv 编号、标题与实验数字来自附件文献总表及本次通用 harness 调研；引用前应按原文核对版本与最新结果。2606.20683 等属于预印本，结论以外推谨慎为先。
