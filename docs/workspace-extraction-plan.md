# 把 Workspace 从 Harness 提取到核心：实施计划

**状态**：已实施（核心层迁移完成；按决定不在 `orchify/harness/__init__.py` 转发 `Workspace` / `WorkspaceError`）  
**范围**：`orchify/harness/workspace.py` 及其调用方  
**目标**：让 Workspace 成为 `orchify` 核心层的通用文件边界组件，Harness 只是它的调用方之一；保留现有 import 路径和 API 行为。

---

## 1. 现状

`orchify/harness/workspace.py`（444 行）自身只依赖标准库，没有任何 `orchify.*` 导入，已经具备独立模块的条件：

- `Workspace`、`WorkspaceError`
- `RWLock`
- `match_glob`、`valid_relative_pattern`
- 内部工具：忽略目录、受保护路径、`resolve`、原子写入、`read_text` / `write_text` / `edit_text` / `glob` / `grep`

调用分布：

- Harness 内 11 个模块直接从 `orchify.harness.workspace` 导入：`artifacts.py`、`isolation.py`、`patch.py`、`permissions.py`、`profile.py`、`prompt.py`、`session.py`、`shell.py`、`team.py`、`tools.py`、`verifier.py`。
- `orchify/harness/__init__.py` 再次导出 `Workspace`、`WorkspaceError`。
- Web 网关 `apps/harness-gateway/server.py` 通过 `from orchify.harness import ... Workspace ...` 使用它。
- 测试：`tests/test_harness_core.py`、`tests/test_harness_patch.py`、`tests/test_harness_contracts.py` 等直接导入或构造 `Workspace`。
- 文档：`docs/general-harness-roadmap.md` 的模块布局仍把它画在 `orchify/harness/` 下面。

约束：

- 核心包当前完全不依赖 `orchify.harness`，提取后必须保持单向依赖：`harness → orchify.workspace`，不能出现反向依赖或循环导入。
- `pyproject.toml` 已声明 `orchify` 包，新增 `orchify/workspace.py` 不需要改打包配置。

---

## 2. 目标结构

```text
orchify/
    workspace.py            # 实现：Workspace / WorkspaceError / RWLock / glob 助手
    __init__.py             # 导出 Workspace、WorkspaceError
    harness/
        workspace.py        # 兼容垫片：只 re-export orchify.workspace 的公共名字
        ...
```

依赖方向：

```text
orchify.workspace  ←  orchify.harness.*  ←  apps/harness-gateway
        ↑
   orchify（顶层导出与核心调用方）
```

`orchify/harness/__init__.py` 不转发 `Workspace` / `WorkspaceError`；
`from orchify.harness import Workspace` 不再受支持。直接从模块路径导入的
`orchify.harness.workspace` 仍保留为兼容垫片。

明确不移动（本阶段保持原位，避免一次改动面过大）：

- `WorkspaceArtifactStore` 和 provenance（仍在 `harness/artifacts.py`）；
- `shell.py` 命令执行；
- `tools.py` 文件工具和 `patch.py` 补丁解析/应用（只把它们对 Workspace 的 import 改到核心模块）；
- 网关自己的 `workspace_entry` / `workspace_list` / `make_workspace` 等会话与 UI 工作区管理逻辑（属于应用层，只把底层 `Workspace` 改为从核心导入）。

后续阶段再评估是否把 `shell.py`、`patch.py` 和文件工具一起提升到核心，避免本轮变成大重构。

---

## 3. 公共 API 与兼容策略

- 新模块 `orchify/workspace.py` 保持现有类名、方法签名、异常类型和行为不变：
  - `Workspace(root, *, state_dir=None, ignored_dirs=None, protected=None)`
  - `resolve` / `display` / `read_lock` / `write_lock`
  - `read_text` / `write_text` / `edit_text` / `write_lock`
  - `glob` / `grep`
  - `match_glob` / `valid_relative_pattern` 继续对 `permissions.py` 可用
- 顶层 `orchify/__init__.py` 增加：
  - `from .workspace import Workspace, WorkspaceError`
  - `__all__` 增加 `Workspace`、`WorkspaceError`
- 新模块定义 `__all__ = ['Workspace', 'WorkspaceError', 'RWLock', 'match_glob', 'valid_relative_pattern']`。
- `orchify/harness/workspace.py` 改成薄垫片：
  ```python
  from orchify.workspace import (
      RWLock, Workspace, WorkspaceError, match_glob, valid_relative_pattern,
  )
  from orchify.workspace import __all__
  ```
  不发出 `DeprecationWarning`，避免现有测试和调用方噪音；文档注明这是兼容层，计划在后续版本再评估移除。
- `orchify/harness/__init__.py` 移除 `Workspace`、`WorkspaceError` 的导入和 `__all__` 条目；`from orchify.harness import Workspace` 不再受支持，需要改用 `from orchify import Workspace` 或 `from orchify.workspace import Workspace`。
- 行为不变：路径越界、受保护路径、`.git` 隐藏、原子写入、CRLF 保留、读写锁语义全部沿用现有实现和测试。

---

## 4. 实施步骤

### 阶段 0：基线与保护（不改变行为）
1. 记录当前测试基线：全部 `tests/`、`apps/harness-gateway/check_gateway.py`。
2. 新增一个针对核心层的测试文件 `tests/test_workspace.py`，把现有 Workspace 行为测试（越界访问、受保护路径、CRLF 编辑、glob/grep、锁语义）用 `from orchify.workspace import ...` 写成核心 API 测试；同时保留 `tests/test_harness_core.py` 现有测试，用来覆盖 Harness 侧兼容导入。

### 阶段 1：移动实现并保留垫片
1. 将 `orchify/harness/workspace.py` 内容移动到 `orchify/workspace.py`（保持代码逐行不变，仅更新模块 docstring 和增加 `__all__`；`git mv` 保留历史）。
2. 新建 `orchify/harness/workspace.py` 兼容垫片，只 re-export 公共 API。
3. 更新 `orchify/__init__.py` 导出和 `__all__`。
4. 从 `orchify/harness/__init__.py` 移除 Workspace/WorkspaceError 的导入和导出。

### 阶段 2：更新内部导入
把以下文件的导入从 `orchify.harness.workspace` 改为 `orchify.workspace`：

| 文件 | 导入 |
|---|---|
| `orchify/harness/artifacts.py` | `Workspace, WorkspaceError` |
| `orchify/harness/isolation.py` | `Workspace` |
| `orchify/harness/patch.py` | `Workspace, WorkspaceError` |
| `orchify/harness/permissions.py` | `Workspace, WorkspaceError, match_glob, valid_relative_pattern` |
| `orchify/harness/profile.py` | `Workspace` |
| `orchify/harness/prompt.py` | `Workspace` |
| `orchify/harness/session.py` | `Workspace, WorkspaceError` |
| `orchify/harness/shell.py` | `Workspace, WorkspaceError` |
| `orchify/harness/team.py` | `Workspace` |
| `orchify/harness/tools.py` | `Workspace, WorkspaceError` |
| `orchify/harness/verifier.py` | `Workspace` |

Web 网关：

- `apps/harness-gateway/server.py`：把 `Workspace` 从 `orchify.harness` 的导入列表移出，改为 `from orchify.workspace import Workspace`；`Session`、`PermissionPolicy` 等继续来自 `orchify.harness`。

测试导入：

- 新增/更新核心测试使用 `orchify.workspace`；
- 至少保留一处 `orchify.harness.workspace` 的导入，专门验证兼容垫片。

### 阶段 3：文档与清理检查
1. 更新 `docs/general-harness-roadmap.md` 的模块布局，把 `workspace.py` 标注为核心层组件，并在说明中写明兼容垫片位置。
2. 更新 `README.md` 的 Coding Harness 权限说明，补充 `Workspace` 现在可以直接从 `orchify` / `orchify.workspace` 导入，以及旧路径仍兼容。
3. 搜索全仓库 `orchify.harness.workspace`、`from orchify.harness import` 中残留的 `Workspace`，确认只保留预期的兼容层引用。
4. 不改 `pyproject.toml`（新模块在 `orchify` 包内自动被打包）。

---

## 5. 验证计划

1. 核心层：
   - `python -m pytest tests/test_workspace.py -q`
   - 断言 `orchify.Workspace is orchify.workspace.Workspace`
   - 断言 `not hasattr(orchify.harness, 'Workspace')`
   - 断言 `orchify.harness.workspace.Workspace is orchify.workspace.Workspace`
   - 单独 `import orchify.workspace` 不应触发 harness 任何模块，确认无循环导入。
2. Harness 回归：
   - `python -m pytest tests/test_harness_core.py tests/test_harness_patch.py tests/test_harness_session.py tests/test_harness_team.py tests/test_harness_contracts.py tests/test_harness_research.py -q`
   - 如有余力运行完整 `python -m pytest -q`。
3. Web 网关回归：
   - 在 `apps/harness-gateway` 下运行 `python -m pytest check_gateway.py -q`（至少覆盖 workspace 隔离、文件工具、apply_patch）。
4. 静态检查：
   - `python -m mypy orchify`（如环境已装 mypy）或至少 `python -m compileall orchify`。
5. 搜索结果检查：
   - 全仓库搜索确认非兼容层不再引用 `orchify.harness.workspace`。

---

## 6. 风险与应对

| 风险 | 应对 |
|---|---|
| 外部代码仍从 `orchify.harness.workspace` 导入 | 保留兼容垫片并继续导出 `WorkspaceError`；文档标为兼容层 |
| 循环导入 | 新模块只依赖标准库；依赖方向固定为 core ← harness ← gateway；单独导入 `orchify.workspace` 验证 |
| 网关和 Harness 对异常类型的捕获不同 | `WorkspaceError` 仍是 `RuntimeError` 子类，类对象保持同一身份（垫片 re-export 同一对象） |
| 测试路径迁移遗漏 | 阶段 2 用全仓库搜索清单核对；保留兼容导入测试 |
| 文档与实现不一致 | 阶段 3 更新 roadmap 和 README；计划文档作为记录保留 |
| 打包漏文件 | `pyproject.toml` 已包含整个 `orchify` 包，新增模块无需额外配置 |

---

## 7. 验收标准

- 可以不导入 `orchify.harness`，直接从 `orchify` 或 `orchify.workspace` 使用 `Workspace` / `WorkspaceError`。
- 旧模块路径 `orchify.harness.workspace` 仍可用且是同一个类；`orchify.harness` 不再转发 `Workspace` / `WorkspaceError`。
- Harness 内部代码和 Web 网关都只依赖核心 `orchify.workspace`。
- 行为不变：现有 Workspace 相关测试、Harness 测试和网关测试全部通过。
- 文档中模块位置和导入示例已更新。
