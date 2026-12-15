# Antigravity 审阅面板（Review Pane）

面向 Antigravity 的右侧边栏原生 **Sidecar UI** 插件（`review-pane/panel`），通过 `plugin://` 直连本机回环端口，在本地与 SSH 远程窗口下均可毫秒级秒开。

## 核心能力

- **待关注总览（只看高层信号，支持一键跳转）**：
  - 展示当前会话名称（直接读取 Antigravity App 会话名）、运行状态、焦点与步骤、以及 Agent 最近一条总结性回复。
  - 汇总远端 PR / CI 失败项、正在运行的任务与子 Agent、工作区代码变更概览、以及真实活跃的 Colab 实例。
  - 每张卡片均支持直接跳转到对应详情页（`查看 PR →`、`查看 CI →`、`查看任务 →`、`查看详情 →`、`查看 Diff →`、`查看 Colab →`）。
- **PR 与 Issue（远端 GitHub）**：通过 `gh` CLI 并行拉取 PR 与 CI check 明细（`statusCheckRollup`）、Issues 以及近期 CI Workflow 记录，SQLite 缓存实现首屏零等待；三栏默认隐藏 `merged` / `closed` / `success` / `cancelled` 等已结束项，顶部支持一键切换 **`显示全部`**。
- **任务与子 Agent（仅展示运行中）**：合并为单一标签页，仅显示正在运行的任务（含 Colab GPU 轮询任务）与正在运行的子 Agent。
- **代码变更与两级提交展开**：支持未提交变更查看与 IDE 一键打开文件；**近期提交**支持一级展开（完整提交说明 + 文件列表）与二级展开（单文件高亮 Diff）。
- **Colab 实时状态与 GPU 轮询申请**：
  - 仅展示 `~/.config/colab-cli/sessions.json` 中的真实活跃实例，并在活跃实例卡片上提供独立的 **`停止实例`**（`colab stop -s <session>`）按钮。
  - 内置 **1 分钟间隔 GPU 轮询申请任务**（严格单次请求防突发限流，`COLAB_CLI_ASSIGN_RETRIES=0`），可选 GPU 型号与 `--high-mem` 参数直接透传自 `colab new --help`。
- **审阅水位线**：SQLite 持久化每个会话的「标记已读」水位线。

## 架构与目录

- **零第三方 Python 依赖**：纯标准库 `python3 -S -B` 驱动 `ThreadingHTTPServer`（[server/sidecar_http.py](server/sidecar_http.py)）与后台预热引擎（[server/engine.py](server/engine.py)）。
- **极简前端构建**：零运行时 npm 依赖，仅用 `esbuild` 将 `ui/src/app.ts` + `styles.css` + `template.html` 打成单个 `~61 KB` 的 `dist/sidecar.html`。

## 安装与开发

```bash
# 1. 构建前端单文件包（仓库已内含 dist/sidecar.html，修改前端时才需重新构建）
cd ui && npm install && npm run build && cd ..

# 2. 软链到 Antigravity 插件目录（自动发现并拉起 Sidecar，无需重启）
mkdir -p ~/.gemini/config/plugins
ln -sfn "$(pwd)" ~/.gemini/config/plugins/review-pane
```

在任意会话的右侧边栏点击 **`+` → `审阅面板`** 即可秒开。

### 可选环境变量

| 变量 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `REVIEW_PANE_WORKSPACE_ROOT` | 扫描 Git 仓库的工作区根目录（支持 `:` 分隔多个路径） | 自动探测 `~/code`、`~/workspace`、`~/projects`、`~/src`、`~/dev` |
| `COLAB_CLI_BIN` | 指定 `colab` CLI 可执行文件路径 | 自动探测 `PATH` 与 `~/.local/bin/colab` |
| `COLAB_CLI_CONFIG_DIR` | `colab-cli` 配置目录 | `~/.config/colab-cli` |

## 版本与 Release 管理

1. 同步更新 `plugin.json`、`ui/package.json`、`server/__init__.py` 版本号并在 [CHANGELOG.md](CHANGELOG.md) 添加版本段落（可用 `python3 scripts/create_release.py --scaffold v0.0.x` 生成模板）。
2. 校验版本一致性与 Release Notes：
   ```bash
   python3 scripts/create_release.py --tag v0.1.0 --check-versions --render-only
   ```
3. 打 tag 并推送（`.github/workflows/release.yml` 自动发布 GitHub Release）：
   ```bash
   git tag -a v0.1.0 -m "Review Pane v0.1.0"
   git push origin v0.1.0
   ```

## License

[MIT](LICENSE)
