# Orchify Harness Web

在已安装 Orchify 的 Python 环境中，使用 Node.js 和 npm。首次运行可在仓库根目录执行以下命令。

```powershell
python -m pip install -r apps/harness-gateway/requirements.txt
.\apps\start-web.ps1
```

打开 http://127.0.0.1:8765 。网关从仓库根目录的 .env 加载默认连接。真实请求会消耗提供商额度。更改环境文件后需要重启网关。

模型思考和 Harness 强度分别控制。拖到 ∞ 并按住直到动画完成，可启用受预算约束的 Harness 持续调度。当前不启用原生 Persistent。持续运行中 Agent 可自主探索、维护目标/任务/步骤清单、创建临时子智能体、交付工作区文件并在完成后主动停止。持续运行默认会自动执行已启用工具。通过输入框的审批菜单可以切换到按策略审批。涉及命令、写入、浏览器、指定委派或 MCP 的自动运行会在发送前提示，已明确选择全部放行的会话除外。达到预算、无进展、手动停止和外部阻塞都可能结束任务。工具调用不设次数上限。执行记录会展示请求、工具结果等细节；运行检查器展示工作区、结束原因、耗时、用量与完整运行配置。PLAN.md 记录早期设计。

这是本机单用户服务。同一网关的浏览器共享会话。聊天记录存放在 .cache/web-local 下的 SQLite 文件中，未加密。请勿公开转发端口。文件工具的默认目录为仓库根目录，可用 HARNESS_WORKSPACE 修改；可在侧栏或顶部的「工作区」中为本机其他目录添加工作区，并按会话切换，删除工作区记录不会删除磁盘文件。应用数据目录、仓库 .cache 与 .env 对文件工具受保护并隐藏。批准终端命令前请检查内容，命令以本机用户权限运行。

## 环境卡片

点击顶栏圆环。在这里可以切换工作区、查看 Git 变更、检查最近 20 次主请求的上下文用量、跳到预算和控制器、打开 Skills 和 MCP、查看运行中的任务。上下文分母来自当次任务配置，使用量取提供商报告的输入加输出，缓存是输入的一部分。老数据缺少逐请求记录时会显示待采集。GitHub 查询需要本机 GitHub CLI，只有点击查询才会联网。

[产品检查、功能入口与发布建议](PRODUCT_REVIEW.md)

## 开发

在 apps/harness-web 下运行 npm.cmd run dev 可使用热更新。默认连接 8765 网关。运行 npm.cmd test 检查前端逻辑。浏览器测试需要 Edge，请使用独立的 HARNESS_HOME、HARNESS_WORKSPACE 和 HARNESS_PORT（默认 8767）启动测试网关，并把 HARNESS_DOTENV 指向空文件或不存在的路径，避免加载真实连接；测试前清空该 HARNESS_HOME 下的 state.db。运行 npm.cmd run e2e 时会自动启动本地模拟模型（e2e/mock-llm.py，端口 8770），不调用真实模型。可用 HARNESS_TEST_URL 指向已有测试页面，用 HARNESS_BACKEND 指定开发服务器的测试网关地址。

在 apps/harness-gateway 下运行 python -m pytest check_gateway.py 测试网关。smoke_live.py 和 smoke_agent.py 会向真实模型发起请求。
