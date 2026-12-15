# Changelog

All notable changes to **Antigravity Review Pane** are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-15

### New Features
- **Native Antigravity Sidecar UI (`review-pane/panel`)**:
  - Right side-pane (`SIDECAR_UI_ENTRYPOINT_AUX_PANE`) served directly over local loopback (`plugin://`), achieving millisecond-level cold & warm opens in both local and SSH remote windows with automatic host light/dark theme sync.
  - Uses exact Antigravity App session names from `annotations/*.pbtxt` and `conversation_summaries.db`, filtering archived sessions and auto-inferring the active git repository/worktree.
- **High-Level Attention Triage (`待关注`)**:
  - Aggregates upper-level review signals: active session progress & latest agent summary, remote PR & CI failures, running tasks & subagents, dirty git summary, and active Colab instances — every card jumps straight to the target section.
- **Remote GitHub Integration (`PR 与 Issue`)**:
  - Parallel `gh` CLI queries for PRs (with per-check `statusCheckRollup` CI status), Issues, and recent GitHub Actions workflow runs, backed by SQLite stale-while-revalidate caching.
  - Hides finished items (`MERGED`, `CLOSED`, `success`, `cancelled`, `skipped`) across all three sub-tabs by default, with a unified **`显示全部`** toggle.
- **Merged Active-Only View (`任务与子 Agent`)**:
  - Strictly displays currently running tasks (including active Colab GPU polling) and currently running child subagents.
- **Code Changes & Two-Level Commit Inspector (`代码变更`)**:
  - Displays unstaged/staged/untracked diffs with one-click IDE file opening (`window.sidecar.ui.toggleAuxPane`) and two-level expandable recent commits (Level 1: commit message body & changed files; Level 2: colorized per-file unified diff).
- **Live Colab State, 1-Minute GPU Poller & Active Stop (`Colab`)**:
  - Reads authoritative active Colab sessions from `~/.config/colab-cli/sessions.json` with an independent **`停止实例`** (`colab stop -s <session>`) button strictly on active instances.
  - Built-in rate-limited (`>= 60s`, `COLAB_CLI_ASSIGN_RETRIES=0`) GPU polling task that dynamically passes through supported `--gpu` candidates and `--high-mem` support directly from `colab new --help`.

### Major Infrastructure Changes
- **Zero-Dependency Pure-Stdlib Python Backend (`server/`)**:
  - Threaded loopback Sidecar HTTP server (`server/sidecar_http.py`) with `X-Sidecar-Token` authentication, background snapshot pre-warmer (`server/engine.py`), revision-fingerprinted `{unchanged: true}` polling, WAL-backed SQLite persistence (`server/state.py`), incremental byte-offset `TranscriptTailer` (`server/transcript.py`), zero-subprocess git repo discovery (`server/git_info.py`), and non-blocking Colab CLI introspection (`server/colab_info.py`).
- **Lightweight Single-Bundle Frontend (`ui/`)**:
  - Zero runtime npm dependencies (`esbuild` dev-only) producing a single `~62 KB` UTF-8 HTML bundle (`dist/sidecar.html`).

### Verification
- Verified clean frontend build (`dist/sidecar.html`), Sidecar HTTP auth & API endpoints, portable workspace repo discovery, GitHub filtering & caching, Colab CLI candidate passthrough & poller lifecycle, and live Antigravity Sidecar registration.

### Breaking / Compatibility Notes
- Initial open-source-ready release (`v0.1.0`). Requires Python 3.10+, `git`, and optionally `gh` CLI (for GitHub tab) and `colab` CLI (for Colab tab).
