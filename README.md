<p align="center">
  <img src="assets/logo.svg" alt="Antigravity Review Pane Logo" width="84" height="84" />
</p>

<h1 align="center">Antigravity Review Pane（审阅面板）</h1>

<p align="center">
  面向 Google Antigravity 的原生右侧边栏 <strong>Sidecar UI</strong> 工程审阅控制台<br/>
  聚合会话高层进展、GitHub PR / Issue / CI、运行中任务与子 Agent、两级 Commit Diff 以及 Colab GPU 轮询管理
</p>

<p align="center">
  <a href="https://github.com/heiheiha798/antigravity-review-pane/actions/workflows/ci.yml">
    <img src="https://github.com/heiheiha798/antigravity-review-pane/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
  <a href="https://github.com/heiheiha798/antigravity-review-pane/releases">
    <img src="https://img.shields.io/github/v/release/heiheiha798/antigravity-review-pane?color=38bdf8" alt="Release" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-22c55e" alt="License: MIT" />
  </a>
  <img src="https://img.shields.io/badge/python-3.10%2B%20stdlib%20only-3b82f6" alt="Zero Python Deps" />
  <img src="https://img.shields.io/badge/bundle-~62KB%20single%20HTML-6366f1" alt="Single HTML Bundle" />
</p>

---

当 Antigravity 会话进入高强度开发与测试阶段（多分支 PR、CI 流水线、后台长任务、子 Agent、Colab GPU 抢卡）时，所有动态混杂在单一聊天流里极难高效 Review。

**Antigravity Review Pane** 通过原生 Sidecar UI（`review-pane/panel`）直连本机回环端口（`plugin://`），在本地与 **SSH 远程窗口**下均可**毫秒级秒开（~30 ms 首屏）**，自动同步宿主亮/暗主题，只呈现真正需要人工关注的高层工程信号。

## 核心能力

| 模块 | 核心特性 |
| :--- | :--- |
| **待关注** | 展示 Antigravity App 原生会话名、当前焦点与步骤、Agent 最近一条总结回复，以及 PR/CI 失败项、运行中任务与子 Agent、未提交代码变更、活跃 Colab 实例，每张卡片一键直达对应详情页。 |
| **PR 与 Issue** | 基于 `gh` CLI 并行拉取远端 PR（含 `statusCheckRollup` 检查明细）、Issue 与 GitHub Actions 记录；三栏默认隐藏 `merged` / `closed` / `success` / `cancelled` 及**已合并或已更新 PR 的过期失败 CI**，支持顶部一键 **`显示全部`**。 |
| **任务与子 Agent** | 合并为单一「仅看活跃」视图，精确追踪并行后台命令、AGY 子 Agent、DeepSeek Harness（`dsh`）与通用 CLI Agent（`qoderclicn` 等），不展示已完成/已取消的历史噪音。 |
| **代码变更** | 展示工作区未提交变更并支持一键在 IDE 侧边栏打开文件；**近期提交**支持一级展开（完整提交说明 + 文件列表）与二级展开（单文件高亮 Unified Diff）。 |
| **Colab** | 支持侧边栏**一键安装 Google Colab CLI**（内置 `bin/setup-colab`，隔离虚拟环境免 sudo）；实时展示 `~/.config/colab-cli/sessions.json` 活跃实例及空闲/占用状态，提供独立 **`停止实例`** 与 **自动保活（默认每 4 分钟）**；内置 **1 分钟限频 GPU 轮询申请任务**（`COLAB_CLI_ASSIGN_RETRIES=0`），GPU 候选型号与 `--high-mem` 参数直接透传自 `colab new --help`。 |

## 性能与架构

- **零第三方 Python 依赖**：纯标准库 `python3 -S -B` 驱动 `ThreadingHTTPServer`（[server/sidecar_http.py](server/sidecar_http.py)）与后台预热引擎（[server/engine.py](server/engine.py)），按 `revision` 预编码 JSON 响应字节，热轮询 `< 0.01 ms`。
- **增量日志与持久缓存**：30 MB+ `transcript.jsonl` 字节偏移增量解析 + 原始字节预过滤；线程局部持久 WAL SQLite 连接池（[server/state.py](server/state.py)）实现 GitHub 与快照 Stale-While-Revalidate 秒开。
- **极简前端单文件包**：零运行时 npm 依赖，仅用 `esbuild` 将 `ui/src/{app.ts,styles.css,template.html}` 打包为单个 `~62 KB` 的 `dist/sidecar.html`，支持构建后自动热刷新与不可见降频轮询。

## 快速安装

> 仓库已内含预构建的 `dist/sidecar.html`，直接软链即可使用；仅在修改前端源码时需要执行构建。

```bash
git clone https://github.com/heiheiha798/antigravity-review-pane.git
cd antigravity-review-pane

# 软链到 Antigravity 插件目录（自动发现并拉起 Sidecar，无需重启）
mkdir -p ~/.gemini/config/plugins
ln -sfn "$(pwd)" ~/.gemini/config/plugins/review-pane
```

在任意 Antigravity 会话右侧边栏点击 **`+` → `审阅面板`** 即可打开。

### 可选环境变量

| 变量 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `REVIEW_PANE_WORKSPACE_ROOT` | 扫描 Git 仓库的工作区根目录（支持 `:` 分隔多个路径） | 自动探测 `~/code`、`~/workspace`、`~/projects`、`~/src`、`~/dev` |
| `COLAB_CLI_BIN` | 指定 `colab` CLI 可执行文件路径 | 自动探测插件运行时目录、`PATH` 与 `~/.local/bin/colab` |
| `COLAB_RUNTIME_DIR` | 一键安装 `google-colab-cli` 的隔离运行时目录 | `~/.gemini/antigravity/plugin_data/review-pane/colab-runtime` |
| `COLAB_CLI_CONFIG_DIR` | `colab-cli` 配置目录 | `~/.config/colab-cli` |
| `REVIEW_PANE_AGENTS_CONFIG` | 自定义 CLI Agent 适配器覆盖/扩展 JSON 路径 | `~/.config/review-pane/agents.json` |

## 通用 CLI Agent 适配器与 `cli-agents` MCP

插件内置零依赖声明式适配器注册表（[agents.json](agents.json) + [server/agent_registry.py](server/agent_registry.py)）与通用 MCP Server（`cli-agents` → `bin/review-pane-agent-mcp`），默认预置 `qoderclicn` 与 `dsh` 两个适配器（可通过用户配置文件扩展其他 CLI），并在侧边栏实时展示就绪状态、运行中工具调用与输出。

### MCP 工具（`cli-agents`）

| 工具 | 说明 |
| :--- | :--- |
| `agent_list_adapters` | 列出所有已配置适配器、安装探测状态、解析到的可执行路径、默认模型与来源（`builtin` / `user`）。 |
| `agent_run` | 同步执行指定适配器并返回 `{session_id, adapter, model, status, elapsed_ms, exit_code, text, stderr_tail}`。 |
| `agent_spawn` | 后台异步启动 CLI Agent，立即返回 `session_id` 支持多路并发。 |
| `agent_wait` | 等待 `agent_spawn` 启动的会话完成并返回结果（支持 `timeout_ms` 超时自动终止）。 |
| `agent_sessions` | 列出所有适配器下运行中与近期的会话摘要。 |

### 用户自定义与覆盖配置

在 `~/.config/review-pane/agents.json`（或 `$REVIEW_PANE_AGENTS_CONFIG`）中可覆盖内置默认参数、追加自定义 CLI，或通过 `"disabled": true` 隐藏不需要的适配器（修改即时生效，无需重启）：

```json
{
  "adapters": [
    {
      "id": "qoderclicn",
      "default_model": "DeepSeek-Flash",
      "timeout_ms": 600000
    },
    {
      "id": "my-cli",
      "label": "My Custom CLI",
      "kind": "oneshot_cli",
      "binary": "my-cli",
      "default_args": ["--non-interactive"],
      "model_flag": "--model",
      "cwd_mode": "subprocess_cwd",
      "prompt_mode": "stdin",
      "output_format": "text"
    }
  ]
}
```

> 原有 `dsh-deepseek` MCP Server（`dsh_run` / `dsh_spawn` / `dsh_wait` / `dsh_sessions`）保持 100% 向后兼容；在 `cli-agents` 中选择 `adapter="dsh"` 同样会无缝委托至 `DshSdkRuntime`。

## 本地开发与测试

```bash
# 运行零依赖 Python 单元测试
python3 -m unittest discover -s tests -v

# 修改前端后重新打包 dist/sidecar.html
cd ui && npm install && npm run build && cd ..
```

## 版本与 Release 管理

1. 同步更新 `plugin.json`、`ui/package.json`、`server/__init__.py` 版本号并在 [CHANGELOG.md](CHANGELOG.md) 添加版本段落（可用 `python3 scripts/create_release.py --scaffold v0.1.x` 生成模板）。
2. 校验版本一致性与 Release Notes：
   ```bash
   python3 scripts/create_release.py --tag v0.1.1 --check-versions --render-only
   ```
3. 打 tag 并推送（`.github/workflows/release.yml` 自动发布 GitHub Release）：
   ```bash
   git tag -a v0.1.1 -m "Review Pane v0.1.1"
   git push origin v0.1.1
   ```

## License

[MIT](LICENSE)
