# 可工程实现的记忆理论：DAM（Decay-Activation Memory）

## 0. 一句话

记忆不是"存储 + 相似度检索"，而是**在有限上下文预算下，对带时效与证据的可信痕迹做激活度竞争，并由复用驱动其从具体经验抽象为稳定知识**。

## 1. 基本对象：记忆痕迹（Trace）

| 字段 | 说明 |
|---|---|
| `id`, `content` | 规范化后的自然语言事实/经验 |
| `type` | episodic（事件）/ semantic（事实）/ procedural（技能/规则） |
| `scope` | 归属键（user_id / project / session）——隔离的硬边界 |
| `valid_from`, `valid_to` | 双时态有效期（世界时间），冲突不覆盖而是关闭区间 |
| `provenance` | 来源事件 id、抽取方式、原文片段（可追溯、可反驳） |
| `confidence` | 抽取置信度 ∈[0,1] |
| `importance` | 写入时估计的长期价值 ∈[0,1] |
| `access[]` | 每次被检索命中并实际使用的时间戳列表 ← 强度的唯一来源 |
| `embedding`, `links[]` | 向量 + 语义/因果/实体边 |

## 2. 唯一的状态变量：激活度 A

$$A(m)= \underbrace{\ln\sum_{i}(t-t_i)^{-d}}_{\text{ACT-R 基础激活：越近越常被用越高}} + w_s\cdot sim(q,m) + w_i\cdot importance + w_c\cdot confidence + w_g\cdot \text{graph\_support}$$

- `d≈0.5`（衰减指数，ACT-R 经验值），`t_i` 为 `access[]` 中每次使用时间。
- `sim` 是查询时项，其余是痕迹固有项 → **固有项可预计算并缓存，查询时只算 `sim`**，这是可工程化的关键。
- 违背"遗忘曲线"只体现在 `A` 的自然衰减上，不做随机丢弃。

## 3. 四个操作（系统全部行为只有这四个）

**W. 写入（Write）**
1. 从一次交互抽取候选事实（LLM，结构化输出）；
2. 强制 `scope` 与 `provenance`；无来源者不入库；
3. 去重/裁决：与同 scope 已有痕迹做三分类 —— `ADD`（新）、`UPDATE`（同一事实新值 → 旧痕迹 `valid_to=t`）、`NOOP`（已存在 → 只追加 `access`）；
4. 建立 `links`（同实体/同主题/时序相邻）。

**R. 检索（Read / 竞争入选）**
1. 候选集 = 向量 top-N ∪ 图 1-hop ∪ 当前 scope 的近期痕迹；
2. 打分 `A(m)`；
3. **预算约束下的入选**：按 `A/len(content)` 贪心装入 token 预算 → 直接产出 working memory 装配块；
4. 输出必须带 `id + valid_from + provenance`（供模型自我校验，防幻觉引用）；
5. 命中但被 `UPDATE` 关闭的痕迹标记为 `stale`，仅在"历史问题"时召回。

**C. 巩固（Consolidate，异步）**
触发条件：某 `scope` 内 `access` 次数 ≥ k 的 episodic 痕迹，或会话结束。
- 多条同主题 episodic → 合成一条 semantic（抽象化、去掉一次性细节）；
- 提升 `importance`，延长半衰期；原 episodic 保留但降权（不删，保可追溯）。

**F. 遗忘（Forget，异步）**
- `A < θ_archive` → 移入冷存储（仍可被图/ID 显式取回）；
- `A < θ_delete` 且超过保留期 → 物理删除；
- 每次 Consolidate 后重算固有项，工作量与写入量同阶。

## 4. 三条理论主张（可作为可证伪预测）

1. **强度即使用**：无需人工维护"重要性"，`access` 序列足以预测未来召回价值（对比固定权重的重要性打分）。
2. **冲突用时间区间而非删除**：双时态使"当前正确"与"曾经正确"同时可答，消除记忆更新导致的旧答覆崩坏。
3. **巩固把 episodic 压成 semantic 才降 token**：长程一致性的成本由异步巩固承担，而非在线全上下文（可测：token/次下降同时 p95 时延下降）。

## 5. 工程落位（无新依赖即可实现）

- 存储：Postgres/SQLite 单表 `traces` + `links` 表 + 向量索引（pgvector/faiss）；`access[]` 用独立表行插入。
- 固有项 `base、importance、confidence、graph_support` 存为预计算列，写入/巩固时更新（增量，不触发全量重算）。
- 异步 worker：`consolidate`、`decay_recompute`、`cold_migration`，队列可幂等。
- 上下文装配器：`retrieve(q, budget)` 返回带引用块的提示片段，供 agent 每轮注入。
- 可观测性：召回命中率、stale 命中率、记忆导致的错误率、token/任务。

## 6. 评测指标（必须同时看，防单指标过拟合）

- 质量：LongMemEval / LOCOMO 上单跳、时序、多跳、开放域四类准确率；
- 成本：每任务 token、p95 时延、记忆库规模增长曲线；
- 安全/正确：过期答案泄漏率（stale leak rate）、无 provenance 输出率；
- 消融：去掉 `d` 衰减、去掉巩固、去掉时间区间，各自 delta。

## 7. 参考基线（对标）

- ACT-R 激活方程（衰减/练习幂律）——提供 `A` 的物理形式；
- MemGPT/Letta（分层存储与分页）、Zep/Graphiti（双时态知识图谱）、Mem0（抽取-合并-检索的增量管线，p95 时延 ↓91%、token ↓90%）、A-MEM（Zettelkasten 式自组织与记忆演化）；
- 综述：arXiv:2504.15965（object/form/time 八象限分类）。

## 8. 与现有系统的差异（贡献点）

上述系统各自只做了一件事（分页 / 图谱时序 / 抽取合并 / 自动链接）。DAM 把它们统一到**单一状态变量 A** 之下，并明确：强度由复用事件产生、冲突由区间表达、成本由异步巩固承担、召回是带预算约束的竞争。因此理论上可证伪，工程上只需一张表 + 一个 worker 队列。
