# Changelog

All notable changes to **Antigravity Review Pane** are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [0.1.25] - 2027-01-01

### New Features
- **Anti-Intrusion Local GPU Re-Hold & Zero-Delay NVML Util-Lag Immunity (`server/local_gpu.py`, `tests/test_local_gpu_isolation.py`, `tests/test_review_pane.py`, #53, #54)**:
  - Fixed `release_lease()` and `_process_pending_rehold_locked()` so re-holding an **already-held** GPU never surrenders the card when another user pokes ("插针") during release/handoff: immediately reclaims available safe free VRAM (`min(hold_mib, int(free_mib * 0.85))`) via shared `_rehold_gpu_locked()`, or queues `pending_rehold(reason="intruder_occupied")` if temporarily full so the card is snapped back as soon as VRAM opens up.
  - Preserved live handoff sentinels across foreign intrusion, transient `EXPAND` failures, and post-restart loss of stdin control (`_is_holder_controllable() == False`), expanding monotonically via `_compute_safe_rehold_mib()` instead of terminating our own sentinel.
  - Hardened `_watchdog_loop` anti-poach sentinel yield and `release_lease` sentinel fast-path to yield exclusively when `_gpu_apps_all_same_uid(...)` holds (never yielding to confirmed foreign poachers, mixed foreign+same-UID apps, or unknown UIDs).
  - Eliminated the 0.5–1.5s 0-VRAM unguarded window caused by NVML's 1-second rolling `utilization_gpu` decay after job exit across `release_lease()`, `_process_pending_rehold_locked()`, `_wait_for_gpu_drain()`, and `_rearm_idle_lease_sentinels()`, while keeping initial `hold_gpu()` strict on unheld GPUs.

### Major Infrastructure Changes
- **GPU 0 Registry Reload & Pending-Rehold Topology Persistence (`server/local_gpu.py`)**:
  - Fixed `_safe_int(0, -1)` returning `-1` (due to `0 or ""`), which previously caused GPU 0 `pending_reholds` and leases to be silently dropped on sidecar restart reload; explicitly preserved `0 -> default_hold_mib` fallback on `hold_mib`/`mib` callers.
  - Persisted `pci_bus_id` and `numa_node` for `pending_reholds` in `_save_registry()` and restored them in `_load_registry()`.
  - Reduced `DEFAULT_DRAIN_POLL_SEC` from `0.1s` to `0.03s` to tighten lease-release drain latency.

### Verification
- Verified `LocalGPUManager` suite (`69/69 OK`), GitHub Actions CI (`Python Tests & UI Build` pass on PR #54), independent `tokencake` R2 `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.25 --check-versions --render-only`.

## [0.1.24] - 2026-12-31

### New Features
- **Resilient Colab Keepalive & Telemetry Probe Error Classification (`server/colab_info.py`, `tests/test_colab_transient_auth.py`, #50, #51)**:
  - Prevented `ProxyError` and other transport/TLS/DNS/connection/WebSocket errors whose message or URL contains `404` or `not found` from being misclassified as expired Colab runtimes (`404`), preserving cached GPU telemetry and using exponential transient backoff (`15s -> 30s -> 60s`) instead of clearing telemetry and entering a 300s expired cooldown.

### Major Infrastructure Changes
- **Unified Transport & Anchored 404 Matching (`server/colab_info.py`)**:
  - Consolidated transient transport detection (`_matches_transient_colab_transport`) across `_TRANSIENT_NETWORK_RE` and `_TRANSIENT_COLAB_EXEC_RE`, scoped `keepalive` matching to timeout/failure phrases, excluded `_PERMANENT_AUTH_ERROR_RE` from `_is_colab_missing_or_unassign_404`, and anchored 404 detection (`_COLAB_MISSING_OR_404_RE`) to avoid unanchored substring false positives (e.g. `/api/kernels/404abc`, `line 404`).
  - Enforced strict error precedence (`auth` -> direct transient transport -> genuine 404 -> log-derived `transient_network`) in `probe_colab_sessions_telemetry` and `ColabKeepaliveManager.tick_once`, and classified standalone proxy/transport failures in `stop_colab_session` as `error_kind="transient_network"`.

### Verification
- Verified full `pytest -q` suite (`238 passed, 134 subtests passed`) and `scripts/create_release.py --tag v0.1.24 --check-versions --render-only`.

## [0.1.23] - 2026-12-30

### New Features
- **Escaped Same-UID GPU Process Sweep on Lease Release (`server/local_gpu.py`, `server/sidecar_http.py`, `tests/test_local_gpu_isolation.py`)**:
  - Prevented GPU hold drops caused by subprocesses that escape the child process group (e.g. `compute-sanitizer` / `TreeLauncherSubreaper` + deadlocked CUDA child) lingering on a released GPU until `pending_rehold` times out after 120s.
  - Added `kill_escaped_gpu_apps=True` to `--run` `/api/gpu/local/release_lease` calls (and enabled the same escaped-app sweep on watchdog `auto_reaped=True` releases), targeting ONLY same-UID non-baseline compute apps lingering on the released GPU while strictly protecting `owner_pid`, `baseline_system_apps`, managed holders/sentinels, sidecar ancestors, and foreign-UID users.

### Major Infrastructure Changes
- **Last-Resort Pending Re-Hold Rescue (`server/local_gpu.py`)**:
  - Added a single non-blocking last-resort same-UID escaped-app sweep outside `self._lock` right before `pending_rehold` abandons a GPU at timeout, extending the deadline by 5s to complete re-hold while preserving immediate fail-closed behavior whenever a foreign-UID process is detected.

### Verification
- Verified full `pytest tests/ -q` suite (including 3 new regression tests reproducing escaped same-UID apps on `--run` release, watchdog `auto_reaped`, and `pending_rehold` last-resort sweep + foreign-UID fail-closed) and `scripts/create_release.py --tag v0.1.23 --check-versions --render-only`.

## [0.1.22] - 2026-12-30

### New Features
- **Live `run_workflow` Subagent & Grandchild Visibility (`server/conversations.py`, `tests/test_review_pane.py`)**:
  - Added a bounds-safe protobuf decoder for `conversation_summaries.raw_summary` (`field 17`: `root_id`, `parent_id`, `subagent_config`, and `run_workflow` origin metadata `17.12.1.{parent_id, step, tool_name, role}`) so child agents spawned via Antigravity's `run_workflow` tool — whose SQL `parent_conversation_id` is empty and `nesting_depth` is `0` — now appear live under **运行中子 Agent** with their exact workflow role, tool label (`run_workflow`), step index, and prompt preview.
  - Also surfaces active grandchildren (`root_id == parent_id`) and paused workflow subagents holding live `/proc` background `run_command` tasks (`waiting_task`).

### Major Infrastructure Changes
- **Top-Level Session Picker Isolation (`server/conversations.py`)**:
  - Filtered `depth=0` `run_workflow` child agents (`agent_name != ''` or non-root `raw_summary` linkage) out of `list_sessions()` so large workflow swarms no longer pollute or starve the top-level session dropdown.
  - Preserved backward compatibility with minimal test SQLite schemas lacking `raw_summary` or `not_fully_idle` columns via `PRAGMA table_info` inspection.

### Verification
- Verified full CPU-only test suite (`pytest tests/ -q`, including new protobuf `run_workflow` / grandchild / top-level isolation test) and `scripts/create_release.py --tag v0.1.22 --check-versions --render-only`.

## [0.1.21] - 2026-12-27

### New Features
- **Sub-1 GiB Idle System/Display VRAM GPU Hold Support (`server/local_gpu.py`, `ui/src/app.ts`, `dist/sidecar.html`, `tests/test_local_gpu_isolation.py`, `tests/test_review_pane.py`)**:
  - Allowed `local_gpu` hold workers to reserve GPUs carrying minimal background/display VRAM usage (strictly `< 1024 MiB` total and external compute-app VRAM, and `<= 10%` GPU utilization, configurable via `REVIEW_PANE_HOLD_MAX_EXISTING_MIB`) to prevent external jobs from poaching NUMA 0 GPUs (#47, #48).
  - Preserved strict `--run` / `--allow-idle` anti-poach boundaries while exposing `is_holdable`, `is_holdable_low_vram`, `status="holdable_low_vram"`, `holdable_low_vram_count`, `hold_max_existing_mib`, and `hold_max_util_pct`.
  - Tracked pre-existing daemon `PID + kernel starttime` (`baseline_system_apps`, failing closed on `None` or PID reuse) across holders, leases, pending re-holds, sentinel `EXPAND`, and standard re-hold so newly launched foreign-UID apps always fail closed even below 1 GiB / 0% utilization.
  - Added `_compute_safe_hold_mib()` sizing from `min(reported_free, total - used)` with a 15% safety margin (refusing safely when `< 64 MiB` after margin) and updated orphan hold-worker detection/reclamation to reclaim sub-1 GiB orphans cleanly while tolerating async VRAM release.
  - Updated the Review Pane UI to render `holdable_low_vram` cards with an enabled Hold (`占用`) button, dynamic `<N GiB`/`MiB` threshold label, and neutral pending-rehold process wording.

### Major Infrastructure Changes
- **SSH-First Colab Telemetry & Hardened Keepalives (`server/colab_info.py`, `server/fleet_ssh.py`, `tests/test_colab_ssh_probe_and_fifo.py`)**:
  - Updated `probe_colab_sessions_telemetry()` and `ColabKeepaliveManager.tick_once()` to prefer OpenSSH `ssh` (using `colab ssh --proxy-mode` as `ProxyCommand`, falling back to `colab exec`) when a valid Ed25519/ECDSA Colab SSH identity is available, propagating `config_dir` via both `COLAB_CLI_CONFIG_DIR` and `--config <sessions.json>` (#45, #46).
  - Hardened OpenSSH keepalive options (`build_colab_ssh_options()` defaults: `ServerAliveInterval=15`, `ServerAliveCountMax=3`, `TCPKeepAlive=yes`, `ConnectTimeout=15`; `build_ssh_options()` adds `TCPKeepAlive=yes` with default `ConnectTimeout=10`), deduplicated single-valued `-o` flags in `_merge_ssh_options_dedup()`, and added `build_colab_ssh_command()` for standalone proxy-mode probes (defaults: `ServerAliveInterval=15`, `ServerAliveCountMax=2`, `TCPKeepAlive=yes`, `ConnectTimeout=10`).
  - Enforced pre-connect and post-connect GPU session guards to prevent expired GPU sessions from auto-creating CPU runtimes and to catch CPU downgrades, with clean fallback to `colab exec`, transient-error cache/ping preservation, bounded exponential backoff, and timeout reaping.
- **Strict FIFO Waiter Reservation for `local_gpu --run --gpu <id> --wait` (`server/local_gpu.py`, `tests/test_colab_ssh_probe_and_fifo.py`)**:
  - Added bounded head-of-line waiter reservations (`waiter_reservation_sec=20.0`) so alive long-poll waiters retain their original `(enqueued_monotonic, seq)` slot across HTTP round-trips without inflating active `waiter_count` (#44, #46).
  - Enforced FIFO priority across explicit-GPU and wildcard acquisitions, immediate dead/zombie `owner_pid` pruning, reservation-expiry wakeup, TTL cleanup for waiter history, `cancel_waiter()` cleanup, and refcounted `_reholding_gpus` tracking to eliminate false `no_held_gpu` failures during brief re-hold gaps.

### Verification
- Verified `python3 -m pytest tests/ -q` (`222 passed, 69 subtests passed, 1 warning`, CPU-only) and `python3 scripts/create_release.py --tag v0.1.21 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None. (Previous release `v0.1.20` already included #39/#40 remote SSH GPU occupancy & subagent background tasks and #41/#42/#43 Colab transient SSL auth error protection & unheld `--gpu --wait` fail-fast.)

## [0.1.20] - 2026-12-27

### New Features
- **Zero-Dependency Multi-Node Fleet Daemon & Multi-GPU Local Pool (`server/fleet.py`, `server/fleet_ssh.py`, `server/local_gpu.py`, `ui/`)**:
  - Added the Multi-Node Fleet Daemon with hot-reloading config on stat change, multi-GPU local pool support, and unified OpenSSH `ControlMaster` transport across SSH and Colab nodes (#10, #27, #28).
  - Added **Build-Outside-Lease** guard, idle-lease warning telemetry, and P0 anti-poach VRAM sentinel for local GPU holds (#34, #35).
  - Added remote SSH GPU occupancy badges and subagent background task visibility in the Review Pane UI (#39).

### Major Infrastructure Changes
- **UI Markdown Infinite-Loop Fix (`ui/src/app.ts`, `dist/sidecar.html`, `tests/test_review_pane.py`)**:
  - Fixed a synchronous infinite loop in `renderMarkdown()` triggered by truncated or standalone leading-pipe (`|`) lines (such as a Markdown table header followed by `<truncated ... bytes>`), which previously froze the Review Pane renderer at 100% CPU on "姝ｅ湪杩炴帴瀹￠槄闈㈡澘...". Added a defensive forward-progress guard and a Node-based regression test.
- **GPU Isolation, Fleet & Colab Reliability Hardening (`server/local_gpu.py`, `server/fleet.py`, `server/colab_auth.py`, `server/colab_info.py`)**:
  - Enforced fail-closed `--allow-idle` boundaries, same-NUMA guards, fleet held-mode enforcement, orphaned hold-worker detection/reclamation, and fail-fast behavior on unheld `--gpu --wait` (#21, #30, #42).
  - Hardened SSH/Colab remote PGID termination, self-timeout PGID watchdogs, in-flight subprocess cancellation, UTF-8 log chunking, and fail-closed handling for expired or CPU-downgraded Colab GPU sessions (#11, #13, #14, #16, #17, #18, #22, #32, #37).
  - Prevented false Colab auth drops on transient SSL/network errors (#41).

### Verification
- Verified `cd ui && npm run build`, `python3 -m unittest discover -s tests`, live `a800-8` snapshot render verification (`4ms`), and `python3 scripts/create_release.py --tag v0.1.20 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.19] - 2026-12-24

### New Features
- **Live Colab GPU Telemetry & SSH Workload Occupancy Detection (`server/colab_info.py`, `server/engine.py`, `server/sidecar_http.py`, `ui/`)**:
  - Piggybacked a read-only NVML/nvidia-smi telemetry probe (`gpu_utilization`, `gpu_memory_used_mib`, `gpu_memory_total_mib`, `active_processes`, `active_process_summary`) onto `ColabKeepaliveManager` pings and cached fresh telemetry with TTL so GPU workloads launched via `colab ssh` or background scripts accurately show as **`occupied`** with live VRAM, utilization, and process details instead of falsely showing `idle`.
  - Added fast same-UID `/proc` detection for active local `colab ssh/exec/run` subprocesses (excluding Review Pane's own keepalive/probe PIDs) so SSH-attached sessions show as occupied immediately even before the first remote telemetry ping.
  - Added an on-demand GPU telemetry refresh button (`↻`, `colab_probe_telemetry` / `POST /api/colab/probe`) on the Colab instances header.

### Major Infrastructure Changes
- **Keepalive Telemetry Refresh & Stop Coordination (`server/colab_info.py`, `tests/test_review_pane.py`)**:
  - Updated `ColabKeepaliveManager` to skip pings only when a `remote_gpu` flock or direct kernel `running` field is active, so SSH/background GPU sessions continue refreshing both kernel liveness and NVML telemetry and cleanly transition back to `idle` once finished.
  - Coordinated manual telemetry probes under per-session locks with cancellation and cache cleanup in `stop_colab_session()`.
  - Added unit tests covering telemetry parsing, keepalive-to-occupied-to-idle transitions, TTL expiry, local `colab ssh` argv parsing, and on-demand `/api/colab/probe` probing.

### Verification
- Verified `cd ui && npm run build`, `python3 -m unittest discover -s tests -v`, independent read-only `dsh` review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.19 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.18] - 2026-12-24

### New Features
- **Protect `~/.config/colab-cli/token.json` from `null.Keyring` Silent Deletion (`bin/setup-colab`, `server/colab_auth.py`, `server/colab_setup.py`, `server/engine.py`)**:
  - Replaced the bare `<colab-runtime>/bin/colab` symlink with an idempotent managed wrapper (`colab-wrapper-v1`) that automatically rewrites unset or `keyring.backends.null.Keyring` (`null.Keyring` / `null`) `PYTHON_KEYRING_BACKEND` values to `keyring.backends.fail.Keyring` whenever `~/.config/colab-cli/token.json` exists, preventing external agents or shell commands from triggering `colab_cli`'s silent `_remove_legacy_token()` deletion and eliminating 30s locked-keyring D-Bus stalls across all terminals.
  - Auto-upgraded existing bare symlinks at `<colab-runtime>/bin/colab` on Review Pane startup and after saving `token.json` (`ensure_colab_bin_wrapper()`), while leaving non-symlink custom binaries untouched.

### Major Infrastructure Changes
- **Wrapper-Aware CLI Metadata & Python Resolution (`server/colab_setup.py`, `server/colab_auth.py`, `tests/test_review_pane.py`)**:
  - Added `unwrap_colab_wrapper_target()` so `resolve_colab_python()` and fast dist-info `METADATA` version probing continue resolving the underlying venv cleanly through the wrapper.
  - Normalized `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring` to `keyring.backends.fail.Keyring` in `build_colab_subprocess_env()` whenever `token.json` exists.
  - Added regression tests covering `null.Keyring` env normalization, live wrapper execution with/without `token.json`, metadata/python unwrapping, and idempotent `bin/setup-colab` runs.

### Verification
- Verified `python3 -m unittest discover -s tests -v`, `cd ui && npm run build`, independent read-only `dsh` review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.18 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.17] - 2026-12-23

### New Features
- **Kill Same-UID GPU Processes on Manual Release (`server/local_gpu.py`, `server/engine.py`, `server/sidecar_http.py`, `ui/`)**:
  - Added opt-in `kill_processes=True` support to `release_gpu`, `release_lease`, and `release_all` (defaulting to `False` for CLI `--run` / watchdog backwards compatibility) and wired Review Pane UI buttons (`释放`, `归还占位`, `释放全部`) to pass `kill_processes: true`.
  - Added a direct `释放` button alongside `归还占位` on active `leased` GPU cards (both Attention and GPU tabs) so users can either terminate the job and return the GPU to the held pool (`归还占位`) or terminate the job and release the GPU back to idle (`释放`).
  - Reported the count of terminated processes in UI toasts and `killed_pids` in API responses.

### Major Infrastructure Changes
- **Safe Multi-User Process-Tree Termination (`server/local_gpu.py`, `tests/test_review_pane.py`)**:
  - Implemented `_kill_owned_gpu_processes` with strict multi-user and self-protection guards: only signals live non-zombie PIDs belonging to `os.getuid()`, excludes `os.getpid()` and all ancestor PIDs plus hold/sentinel/standby workers of other GPUs, walks `/proc/<pid>/stat` descendants of leased `owner_pid` and GPU compute apps, escalates `SIGTERM -> SIGKILL` outside `self._lock`, and re-scans for late-spawned children before `SIGKILL`.
  - Persisted `owner_pid` into `pending_rehold` records so releasing a pending-rehold GPU also cleans up its owner process tree.
  - Added unit tests covering real subprocess parent/child termination, immediate re-hold after `release_lease(..., kill_processes=True)`, cross-user/ancestor/other-holder isolation, and backwards-compatible `kill_processes=False` defaults.

### Verification
- Verified `cd ui && npm run build`, `python3 -m unittest discover -s tests -v`, independent read-only `dsh` review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.17 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None (`kill_processes` defaults to `False` on backend/HTTP APIs so CLI `--run` and watchdog teardown remain unchanged).

## [0.1.16] - 2026-12-23

### New Features
- **Top-Bar Refresh Button (`↻`) Dedicated to Review Pane Self-Update (`server/self_update.py`, `server/engine.py`, `ui/`)**:
  - Decoupled the top-bar `↻` button completely from the active workspace's GitHub PR/Issue refresh: clicking `↻` now directly checks and fast-forwards Review Pane itself against `origin` (`plugin_apply_update` with `sync_origin=True`), refreshes the `latest_release.txt` cache, restarts the sidecar, and reloads the UI into the new version (or reports the current version/commit when already up to date).
  - Supported fast-forwarding both new Release tags and untagged commits on `origin/<branch>` (while safely refusing dirty working trees and preserving local-ahead commits).

### Major Infrastructure Changes
- **Instant Sidecar Respawn Detection (`server/sidecar_http.py`, `ui/src/app.ts`, `tests/test_self_update.py`)**:
  - Exposed `pid` in `/healthz` and `previous_pid` in `plugin_apply_update` responses so the UI reloads immediately after same-version commit updates instead of waiting for a fallback timeout.
  - Added unit tests covering `sync_origin=True` fast-forward of untagged commits, `already_latest` idempotency, and local-ahead protection.

### Verification
- Verified `cd ui && npm run build`, `python3 -m unittest discover -s tests -v`, independent read-only `dsh` review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.16 --check-versions --render-only`.

### Breaking / Compatibility Notes
- Workspace PR/Issue manual refresh remains available inside the **PR 与 Issue** tab (`refresh-gh`); the top-bar `↻` button now updates Review Pane itself only.

## [0.1.15] - 2026-12-23

### New Features
- **Resilient Colab Session Stop & Stale-Session 404 Reconciliation (`server/colab_info.py`, `ui/src/app.ts`)**:
  - Automatically reconciles `colab stop` HTTP `404 Not Found` errors on `/tun/m/unassign/<endpoint>` via `colab sessions`, pruning stale local `sessions.json` entries when Google Colab confirms the runtime is already terminated and showing a clear confirmation toast.
  - Strips Rich box-drawing tracebacks from non-auth `colab stop` failures so UI toasts display the concise root-cause error line while preserving `v0.1.14` auth error classification.

### Major Infrastructure Changes
- **Per-Session Colab Lifecycle Serialization (`server/colab_info.py`, `tests/test_review_pane.py`)**:
  - Serialized `stop_colab_session()` against in-flight post-assign `colab exec` probes (`ColabPollerManager`) and keepalive pings (`ColabKeepaliveManager`) using per-session locks and immediate subprocess cancellation, preventing a finishing `colab exec` from resurrecting a freshly terminated session back into `~/.config/colab-cli/sessions.json`.

### Verification
- Built `dist/sidecar.html`, verified `scripts/create_release.py --tag v0.1.15 --check-versions --render-only`, and verified the full unit test suite (including 4 new tests covering 404 stale-session pruning, clean error formatting, poller-probe stop race, and keepalive-ping stop race).

## [0.1.14] - 2026-12-23

### New Features
- **Two-Step Colab Setup & Interactive In-Pane OAuth2 Auth (`server/colab_auth.py`, `server/engine.py`, `server/sidecar_http.py`, `ui/`)**:
  - Split Colab onboarding into two explicit steps with dedicated header buttons and cards: **1. 安装 Colab CLI** and **2. Colab 授权登录** (`GET /api/colab/auth/status`, `POST /api/colab/auth/{start,submit,cancel,logout}`).
  - Rendered the Google OAuth2 authorization URL directly inside the Review Pane with one-click copy (`复制链接`), browser open (`浏览器打开`), and an inline authorization code submission box (`提交授权码`) plus logout/re-auth controls.
  - Added headless/SSH Linux Keyring fallback: when GNOME Keyring `Login` collection is locked (`Failed to unlock the collection!`), automatically persists the OAuth2 token atomically with `0600` permissions to `~/.config/colab-cli/token.json` and injects `PYTHON_KEYRING_BACKEND=keyring.backends.fail.Keyring` on subsequent `colab` invocations to avoid 30s D-Bus unlock stalls.
- **Distinct Auth Failure vs GPU Capacity Shortage Reporting (`server/colab_info.py`, `ui/`)**:
  - Added `classify_colab_error()` and `error_kind` (`auth` vs `capacity`) to `ColabPollerManager`: auth/keyring failures now fail fast (`status="error"`, red `鉴权失败（已停止）` pill + direct `立即授权登录` button) instead of retrying every 60s with a truncated `Enter the authorization code:` line.
  - Filtered noisy OS keyring warnings when extracting real GPU allocation/capacity failure summaries.

### Major Infrastructure Changes
- **Non-Interactive Colab Subprocess Hardening (`server/colab_info.py`, `server/colab_auth.py`, `tests/test_review_pane.py`)**:
  - Passed `stdin=subprocess.DEVNULL` and unified `build_colab_subprocess_env()` across `colab new`, `colab usage`, `colab stop`, and `ColabKeepaliveManager` pings.
  - Added non-blocking cached auth/keyring probe (`secretstorage` `is_locked()` pre-check) wired into `ENGINE` snapshots and fingerprint invalidation.
  - Added unit tests covering auth vs capacity error classification, `PYTHON_KEYRING_BACKEND` fallback env injection, poller fail-fast vs capacity retry, and interactive OAuth2 HTTP endpoints.

### Verification
- Verified `cd ui && npm run build`, `PYTHONPATH=. pytest -q tests/` (`97 passed`), live `ColabAuthManager` OAuth2 URL generation against local `google-colab-cli 0.8.1`, independent read-only review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.14 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.13] - 2026-12-22

### New Features
- **MCP PR-Review Read-Only Contract & `prompt_file` Support (`server/agent_mcp.py`, `server/dsh_mcp.py`, `server/agent_registry.py`)**:
  - Added mutually exclusive `prompt` / `prompt_file` support to `agent_spawn`, `agent_run`, `dsh_spawn`, and `dsh_run` (rejects missing, empty, both-provided, relative paths, symlinks, non-regular files, and invalid UTF-8 with `O_NOFOLLOW`).
  - Added optional `provider` parameter to `agent_spawn` and `agent_run`.
  - Fixed `dsh` routing in `AgentRuntime.spawn_session()`: when `provider`, `model`, or non-empty `extra_args` are passed (e.g. `--permission-mode read-only`), spawns an isolated `dsh --profile headless --json ... -` subprocess with a temporary `--patch` overlay for `agent-default-model` (cleaned up in `finally`) and `DSH_PERMISSION_MODE` env propagation instead of routing into the shared `workspace-write` `dsh sdk` daemon. Bare `adapter="dsh"` calls continue using `dsh_sdk`.
  - Added deterministic `extract_permission_mode()` and `extract_tools_from_argv()` parsing from the final effective argv (last flag wins) and stripped conflicting default `--permission-mode` flags (e.g. `qoderclicn` `bypass_permissions`) when overridden by `extra_args`.
  - Persisted full untruncated assistant output atomically to `output_<safe_sid>.txt` directly inside `telemetry_dir` on completion and emitted `output_path`, `output_sha256`, `permission_mode`, `provider`, `model`, and optional `tools` in `agent_subagents_<pid>.json` (and `permission_mode: "workspace-write"`, `output_path`, `output_sha256` in `dsh_subagents_<pid>.json`).

### Major Infrastructure Changes
- **Headless `dsh --json` Event Parsing & Cross-Repo Verification (`server/agent_registry.py`, `server/agent_mcp.py`, `tests/test_agent_registry.py`)**:
  - Excluded `thinking`, `status`, `tool_result`, `session`, and `error` events from assistant output text so reasoning tokens never leak into `latest_output` or final text.
  - Prioritized lossless terminal `final` event text (including empty string `""`), cleared `active_tool` on `tool_result`, accumulated step `usage` tokens from `step_end`, and included JSON `error` messages in transient API auto-retry detection.

### Verification
- Verified `pytest -q tests/` (`92 passed`), `dsh --profile headless --patch <tmp> --dump-config` (`rc=0`), and cross-repo verification with BridgeMoE's `verify_mcp_review_session` (`dsh` headless read-only PASS, `qoderclicn` `dont_ask` + RO tools PASS, `dsh sdk` `workspace-write` rejected fail-closed).

## [0.1.12] - 2026-12-21

### New Features
- **NUMA-Aware Dynamic Local GPU Pool (`server/local_gpu.py`, `server/sidecar_http.py`, `ui/`)**:
  - Added per-GPU PCI/NUMA topology discovery (`pci_bus_id`, `numa_node`) cached from NVML + Linux sysfs and persisted into `state["gpus"]`, `holders`, and `leases`.
  - Added NUMA-aware scheduling policies (`one-per-numa` default when `gpu_index` is omitted, plus `spread` and `any`) and `workload_class` (`benchmark`, `verify`, `default`), while strictly enforcing `held_only=True` by default.
  - Added event-driven FIFO wait queue (`--wait`, `--wait-timeout`, `wait_sec`, `waiter_id`) waking waiters in `<50ms` whenever a lease releases, a dead holder is pruned, or the user claims a new GPU in the Review Pane UI.
  - Added automatic NUMA binding (`--numa-bind` default when `numactl` is available) and exported `LOCAL_GPU_INDEX`, `LOCAL_GPU_NUMA_NODE`, `LOCAL_GPU_LEASE_ID`, and `LOCAL_GPU_WORKLOAD_CLASS`.
  - Upgraded Review Pane UI cards with `NUMA N`, `bench`/`verify`, `draining` badges, and live `waiters` queue status.

### Major Infrastructure Changes
- **Graceful Drain & Concurrency Hardening (`server/local_gpu.py`, `tests/test_review_pane.py`)**:
  - Fixed `release_gpu(force=False)` on actively leased GPUs to mark `rehold_on_release=False` + `draining=True` while preserving lease/NUMA tracking until job completion (never dropping tracking mid-run).
  - Hardened release-lease re-hold wake ordering, signal exit status (`128 + signum`), prune/pending-rehold waiter wakeups, and HTTP 401/403/5xx URL/token refresh retries on lease release.

### Verification
- Verified `pytest -q tests/` (`86 passed`), `cd ui && npm run build`, independent read-only review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.12 --check-versions --render-only`.

## [0.1.11] - 2026-12-20

### New Features
- **NVML v2 Memory Accounting Support (`server/local_gpu.py`)**:
  - Added `_NvmlMemoryV2` (`nvmlDeviceGetMemoryInfo_v2`) support in `_NVMLQueryClient` with automatic fallback to legacy v1 `nvmlDeviceGetMemoryInfo` on older NVIDIA drivers.

### Major Infrastructure Changes
- **Fix Idle A800 Misclassification & Post-Lease Re-Hold Failure (`server/local_gpu.py`, `tests/test_review_pane.py`)**:
  - Excluded driver/ECC reserved VRAM (`768 MiB` on A800-80GB + Driver 580) from `memory_used_mib` via NVML v2, fixing the `v0.1.10` regression where empty 0-process GPUs reported `768 MiB > IDLE_MEM_THRESHOLD_MIB (500 MiB)`, appeared as `other_busy`, and aborted post-lease `pending_rehold`.
  - Added unit regression test `test_nvml_query_client_prefers_memory_info_v2_excluding_driver_reserved` (`72/72` passing).

### Verification
- Verified `python3 -m unittest discover -s tests` (`72/72` passing), live A800 GPU 1 query (`memory_used_mib = 0`), and `scripts/create_release.py --tag v0.1.11 --check-versions --render-only`.

## [0.1.10] - 2026-12-18

### New Features
- **Zero-Gap Local GPU Handoff (`SHRINK`/`EXPAND` + Warm Standby) (`server/local_gpu.py`)**:
  - Upgraded `--hold-worker` with a `--control-stdin` line protocol (`SHRINK`, `EXPAND`, `HOLD`, `QUIT`) tracking multi-chunk allocations so both `acquire_lease` (`SHRINK` to 1024 MiB sentinel) and `release_lease` (`EXPAND` via monotonic delta `cudaMalloc`) never drop VRAM to 0 MiB during short jobs or Python/CUDA startup, eliminating the 1–8s empty-GPU race window on shared hosts.
  - Added fast `50 ms` handoff sentinel retirement the moment a leased job creates its CUDA context, paired with pre-warmed 0-VRAM `--standby` holder promotion for sub-150ms re-hold when the job exits.
  - Added explicit `--claim-idle` / `claim_idle=True` opt-in (respecting `max_hold_cards`) to claim and re-hold an unheld idle GPU on release while preserving `--allow-idle`'s never-rehold invariant.

### Major Infrastructure Changes
- **Direct Pure-Stdlib NVML Query + Fail-Closed Fallback (`server/local_gpu.py`)**:
  - Replaced hot-path `nvidia-smi` subprocess forks with pure-stdlib `ctypes` NVML (`libnvidia-ml.so.1`) queries (automatically falling back to `nvidia-smi` if NVML or its process-query API fails), eliminating 2.5s timeout flakes under heavy CPU load.
- **Hardened Hold Durability Across Transient Errors & Sidecar Restarts (`server/local_gpu.py`, `server/sidecar_http.py`)**:
  - Queued `pending_rehold` (`reason="smi_unavailable"`) instead of abandoning a hold when a transient GPU query error occurs during `release_lease`.
  - Re-read `sidecar_url.txt` / `sidecar_token.txt` once in `_run_with_lease`'s `finally` block so long-running jobs still cleanly release their lease if the sidecar restarted onto a new ephemeral port mid-run.
  - Preserved active VRAM holds across sidecar restarts on `stdin` EOF while auto-exiting 0-VRAM standby workers cleanly.
  - Hardened `_terminate_holder`, `release_all`, and registry load with `is_holder_pid_alive` cmdline verification to prevent signaling unrelated reused PIDs after restart, and enforced non-sentinel VRAM threshold checks on the sentinel `EXPAND` fast path.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (71/71 passing, including real subprocess zero-gap `SHRINK`/`EXPAND` + standby EOF, non-sentinel VRAM fail-closed, stale PID guard, transient query retry, `claim_idle` cap, and live NVML schema tests), independent Round 3 DS Review `VERDICT: SIGN-OFF`, and `scripts/create_release.py --tag v0.1.10 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.9] - 2026-12-18

### New Features
- **One-Click Plugin Self-Update (Multi-Node Sync)**:
  - Added a top-bar `↑ vX.Y.Z` update button that appears **only** when a newer remote GitHub Release exists.
  - Clicking the button safely verifies a clean git working tree, fetches remote tags, fast-forwards to the latest release tag, gracefully restarts the Sidecar process, and automatically reloads the panel into the new version.
- **Ultra-Low-Overhead Daily Release Check (`latest_release.txt`)**:
  - Checks the remote GitHub Release at most once per 24 hours (`86400s`), caching `checked_at`, `latest_tag`, and `release_url` in a tiny plain-text file (`<data_dir>/latest_release.txt`) with zero disk/network IO on hot polls.

### Major Infrastructure Changes
- Added pure-stdlib `server/self_update.py` (`SelfUpdateManager`, SemVer comparator, `urllib` primary + `gh` CLI fallback) wired into `server/engine.py` (`plugin_update` snapshot field & `plugin_apply_update` action) and `ui/src/{template.html,styles.css,app.ts}`.
- Added unit tests in `tests/test_self_update.py` covering SemVer comparison, 24h `.txt` cache deduplication, dirty-tree protection, and end-to-end git fast-forward updates.

### Verification
- Verified `python3 -m unittest discover -s tests -v`, clean `npm run build` (`dist/sidecar.html`), live remote release check + `latest_release.txt` cache, `scripts/create_release.py --tag v0.1.9 --check-versions --render-only`, and live Sidecar respawn.

### Breaking / Compatibility Notes
- None.

## [0.1.8] - 2026-12-18

### New Features
- **Consistent Harness Naming for `dsh` Subagents**:
  - Replaced the hardcoded vendor/model label `DeepSeek` on `dsh` subagent pills and default titles with the harness name `DeepSeek Harness` (reading `adapter_label` from `agents.json` / user overrides), aligning cleanly alongside `Qoder CLI CN` and `AGY`.

### Major Infrastructure Changes
- Exposed `adapter` and `adapter_label` consistently for `dsh` subagents in `server/conversations.py` (`list_running_dsh_subagents()` / `get_dsh_subagent_detail()`) and wired `ui/src/app.ts` to render `adapter_label` dynamically.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (61/61 passing), clean `npm run build` (`dist/sidecar.html`), `agy plugin validate`, and `scripts/create_release.py --tag v0.1.8 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.7] - 2026-12-18

### New Features
- **AGY Subagent Multi-State Classification & Background Task Visibility**:
  - Detected active AGY child subagents waiting on background tasks or async wakeups (`not_fully_idle=1` or live `/proc` processes) that were previously hidden while their LLM turn was paused (`CASCADE_RUN_STATUS_IDLE`).
  - Added distinct subagent state badges in the Sidecar UI: **运行中** (`running`), **等待后台任务** (`waiting_task`, with the exact live background command summary attached), **等待唤醒** (`waiting`), and **停止中** (`cancelling`).

### Major Infrastructure Changes
- Added single-pass `probe_live_run_command_tasks_by_conversation()` in `server/proc_tasks.py` and expanded `proc_tasks_fingerprint()` across conversations so parent and child background task changes refresh immediately.
- Added `classify_subagent_state()` and `not_fully_idle` + `/proc` reconciliation in `server/conversations.py` (`list_running_child_subagents()`) and tracked `subagent_state` + `background_tasks` in `server/engine.py` snapshot fingerprints.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (61/61 passing), clean `npm run build` (`dist/sidecar.html`), `agy plugin validate`, `scripts/create_release.py --tag v0.1.7 --check-versions --render-only`, and live Sidecar verification on active multi-subagent sessions.

### Breaking / Compatibility Notes
- None.

## [0.1.6] - 2026-12-17

### New Features
- **Stable Alphabetical Subagent Ordering**:
  - Sorted running subagent cards deterministically in case-insensitive alphabetical order by role (with unique ID tie-breaker) instead of `update_time`, preventing cards from jumping and reshuffling during high-concurrency streaming updates.

### Major Infrastructure Changes
- Added shared `subagent_sort_key()` in `server/conversations.py` and applied it consistently across `list_running_child_subagents()`, `list_running_dsh_subagents()`, and the merged `running_subagents` list in `server/engine.py`.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (60/60 passing), `npm run build`, `agy plugin validate`, and `scripts/create_release.py --tag v0.1.6 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.5] - 2026-12-17

### New Features
- **OS-Level Process-Tree Background Task Liveness (`server/proc_tasks.py`)**:
  - Replaced fragile stdout string-matching task liveness heuristics with kernel-verified Linux `/proc` process-tree inspection: reads structured `ANTIGRAVITY_SOURCE_METADATA` (`tool.toolCall.name == "run_command"`) strictly from live non-zombie descendants of `language_server`, eliminating ghost tasks caused by command stdout (such as `=== STILL RUNNING ===`) and transcript tail truncation.

### Major Infrastructure Changes
- **Authoritative `/proc` Probe + Structured Transcript Fallback**:
  - Wired `probe_live_run_command_tasks()` and `proc_tasks_fingerprint()` into `server/engine.py` snapshot builds, hot-cache invalidation, snapshot fingerprints, and disk-cache hydration.
  - Upgraded `server/transcript.py` fallback (`_ingest_generic` / `_ingest_system_message`) to prefer structured JSON `status` (`RUNNING`/`DONE`/`CANCELED`/`ERROR`) and `exit_code` fields and inspect only the system-message envelope before `Command output:`.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (59/59 passing, including `TestProcTasks` and structured transcript regression tests), `agy plugin validate`, `scripts/create_release.py --tag v0.1.5 --check-versions --render-only`, and live Sidecar verification on an active multi-task session.

### Breaking / Compatibility Notes
- None.

## [0.1.4] - 2026-12-17

### New Features
- **Colab GPU SM Architecture Labels**:
  - Annotated currently supported Google Colab GPU tiers with their exact architecture-accelerated SM targets (`T4(sm75)`, `L4(sm89)`, `G4(sm120a)`, `H100(sm90a)`, `A100(sm80)`) across the Colab GPU selector dropdown, active Colab session pills, and GPU polling cards, while keeping raw CLI option values intact and passing unknown/unsupported names through unmodified.

### Major Infrastructure Changes
- Added `COLAB_GPU_SM_MAP`, `lookup_colab_gpu_sm()`, and `format_colab_gpu_label()` in `server/colab_info.py`, exposing `gpu_sm_map` on `get_colab_cli_options()` and `accelerator_sm` on parsed active Colab sessions without affecting local GPU cards.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (56/56 passing), clean `npm run build` (`dist/sidecar.html`), `agy plugin validate`, and `scripts/create_release.py --tag v0.1.4 --check-versions --render-only`.

### Breaking / Compatibility Notes
- None.

## [0.1.3] - 2026-12-17

### New Features
- **One-Click Google Colab CLI Setup (`bin/setup-colab` + Sidecar UI)**:
  - Bundled an idempotent installer script (`bin/setup-colab`) that installs `google-colab-cli` into an isolated Python `>=3.12` virtual environment inside the plugin runtime directory (preferring `uv`, falling back to system Python `>=3.12` or portable `uv`, without requiring `sudo`) and exposes convenience symlinks at `~/.local/bin/colab`.
  - Added **一键安装 Colab CLI** / **Colab CLI 已就绪** controls, real-time step & log banner, runtime path/version inspector, re-detect (`检测`), and force reinstall (`重装`) directly inside the **Colab** tab, plus an inline install button inside the missing-CLI warning banner.

### Major Infrastructure Changes
- **Colab Setup Manager & HTTP/Engine Wiring (`server/colab_setup.py`)**:
  - Added thread-safe `ColabSetupManager` with fast venv `METADATA` version probing, background installation worker, live `[step]` progress streaming, and automatic `colab_info` CLI options cache invalidation upon install completion so `--gpu` candidates and `--high-mem` populate immediately.
  - Exposed `GET /api/colab/status`, `POST /api/colab/install`, and Engine actions `colab_setup_status`, `colab_setup_install`, `colab_setup_dismiss`, with `colab_setup` tracked in snapshot fingerprints.
  - Extended `resolve_colab_bin()` in `server/colab_info.py` to auto-discover binaries installed in `$COLAB_RUNTIME_DIR`.

### Verification
- Verified `python3 -m unittest discover -s tests -v` (55/55 passing), clean `npm run build` (`dist/sidecar.html`), `agy plugin validate`, `scripts/create_release.py --tag v0.1.3 --check-versions --render-only`, and live end-to-end execution of `bin/setup-colab` installing `google-colab-cli 0.8.1` with live GPU candidate discovery (`T4`, `L4`, `G4`, `H100`, `A100`).

### Breaking / Compatibility Notes
- None.

## [0.1.2] - 2026-12-15

### New Features
- **Rich Markdown & Visual Step Progress in Session Overview (`会话高层进展`)**:
  - Added a zero-dependency XSS-safe Markdown renderer (`renderMarkdown`) supporting headings, bold text, inline/fenced code, lists, tables, external links (`https://`), and direct IDE side-pane file links (`file://`).
  - Added an inline visual progress bar and highlighted step checklist directly inside the session overview card, with smooth CSS fade-collapse (`展开全文 ▾` / `收起 ▴`) and a 4,000-character message buffer.
- **Open-Source Launch Polish**:
  - Updated `README.md` with centered SVG logo (`assets/logo.svg`), CI/Release/MIT/Zero-Deps badges, feature matrix, and install/test docs.

### Major Infrastructure Changes
- Expanded `latest_agent_message` capture cap from 800 to 4,000 chars in `server/transcript.py` while keeping snapshot payload compact (`~68 KB` single HTML bundle).

### Verification
- Verified `python3 -m unittest discover -s tests -v` (6/6 passing), clean `npm run build` (`67.8 KB`), `v0.1.2` version parity, full git-history zero-leak audit, and live Sidecar hot-reload.

### Breaking / Compatibility Notes
- None.

## [0.1.1] - 2026-12-15

### New Features
- **Accurate Running-Task & Superseded-CI Tracking**:
  - Fixed parallel `run_command` positional attribution, `manage_task(kill)` / `Step was canceled` handling, and response-header anchoring so `任务与子 Agent` matches Antigravity App's live running tasks exactly.
  - Suppressed obsolete CI workflow failures belonging to already-merged/closed PRs, outdated PR commit SHAs, or workflows superseded by newer runs.
- **Seamless Frontend Hot-Reload & Adaptive Polling**:
  - Automatically reloads an open Sidecar panel when `dist/sidecar.html` updates (`ui_hash` tracking) and slows background polling from `2.5s` to `10s` while the pane is hidden (`visibilitychange`).

### Major Infrastructure Changes
- **Backend Latency, Payload & Memory Optimizations**:
  - Pruned dead historical transcript buffers and skipped irrelevant planner JSON turns at the raw-byte level in `server/transcript.py`, speeding up cold 6MB transcript tailing by ~4–5×.
  - Pre-serialized hot snapshot JSON bytes once per revision inside `BackgroundSnapshotEngine` so `POST /api/action poll_local_state` serves directly without per-request `json.dumps`.
  - Added thread-local persistent SQLite connections + bounded `snapshot_cache` pruning + auto-`VACUUM` in `server/state.py`, mtime-cached `get_session_meta()` in `server/conversations.py`, and `schema_version=2` + zero historical check arrays on merged/closed PRs in `server/github_info.py`.
- **Open-Source Testing & CI**:
  - Added zero-dependency Python `unittest` suite (`tests/test_review_pane.py`) and GitHub Actions CI workflow (`.github/workflows/ci.yml`).

### Verification
- Verified `python3 -m unittest discover -s tests -v`, clean `npm run build`, before/after performance benchmarks on 30MB+ transcripts, zero-leak repo scan, and live Sidecar respawn.

### Breaking / Compatibility Notes
- None.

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
