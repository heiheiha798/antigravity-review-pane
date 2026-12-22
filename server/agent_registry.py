"""Declarative CLI Agent Adapter Registry (100% Python 3 stdlib, zero external deps).

Loads built-in adapters from `<plugin_root>/agents.json` and merges optional user
overrides/additions from `~/.config/review-pane/agents.json` (or `$REVIEW_PANE_AGENTS_CONFIG`).
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from server.dsh_setup import (
    find_dsh_binary,
    get_dsh_home,
    inspect_cordis_patch,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
BUILTIN_AGENTS_CONFIG = ROOT_DIR / "agents.json"
DEFAULT_TIMEOUT_MS = 600_000

VALID_KINDS = ("oneshot_cli", "dsh_sdk")
VALID_PROMPT_MODES = ("stdin", "arg", "flag")
VALID_CWD_MODES = ("flag", "subprocess_cwd")
VALID_OUTPUT_FORMATS = ("text", "jsonl")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def get_builtin_agents_config_path(override: Path | str | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser()
    return BUILTIN_AGENTS_CONFIG


def get_user_agents_config_path(override: Path | str | None = None) -> Path:
    if override is not None:
        return Path(override).expanduser()
    env_path = os.environ.get("REVIEW_PANE_AGENTS_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / ".config" / "review-pane" / "agents.json"


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(str(path), os.X_OK)
    except OSError:
        return False


@dataclass
class AdapterSpec:
    id: str
    label: str
    kind: str = "oneshot_cli"
    binary: str = ""
    binary_candidates: list[str] = field(default_factory=list)
    default_model: str = ""
    default_args: list[str] = field(default_factory=list)
    model_flag: str = ""
    cwd_flag: str = ""
    cwd_mode: str = "subprocess_cwd"
    prompt_mode: str = "stdin"
    prompt_flag: str = ""
    output_format: str = "text"
    env: dict[str, str] = field(default_factory=dict)
    timeout_ms: int = DEFAULT_TIMEOUT_MS
    source: str = "builtin"

    @classmethod
    def from_raw(cls, raw: dict[str, Any], *, source: str = "builtin") -> AdapterSpec:
        if not isinstance(raw, dict):
            raise ValueError("Adapter entry must be a JSON object")
        adapter_id = str(raw.get("id") or "").strip()
        if not adapter_id:
            raise ValueError("Adapter entry missing non-empty 'id'")

        label = str(raw.get("label") or "").strip() or adapter_id
        kind = str(raw.get("kind") or "oneshot_cli").strip()
        if kind not in VALID_KINDS:
            raise ValueError(f"Adapter {adapter_id!r} has invalid kind {kind!r}; expected one of {VALID_KINDS}")

        binary = str(raw.get("binary") or "").strip()
        raw_candidates = raw.get("binary_candidates")
        if raw_candidates is None:
            binary_candidates: list[str] = []
        elif isinstance(raw_candidates, list):
            binary_candidates = [str(c).strip() for c in raw_candidates if str(c).strip()]
        else:
            raise ValueError(f"Adapter {adapter_id!r} field 'binary_candidates' must be a list")

        default_model = str(raw.get("default_model") or "").strip()

        raw_args = raw.get("default_args")
        if raw_args is None:
            default_args: list[str] = []
        elif isinstance(raw_args, list):
            default_args = [str(a) for a in raw_args]
        else:
            raise ValueError(f"Adapter {adapter_id!r} field 'default_args' must be a list")

        model_flag = str(raw.get("model_flag") or "").strip()
        cwd_flag = str(raw.get("cwd_flag") or "").strip()

        raw_cwd_mode = str(raw.get("cwd_mode") or "").strip()
        if raw_cwd_mode:
            cwd_mode = raw_cwd_mode
        else:
            cwd_mode = "flag" if cwd_flag else "subprocess_cwd"
        if cwd_mode not in VALID_CWD_MODES:
            raise ValueError(
                f"Adapter {adapter_id!r} has invalid cwd_mode {cwd_mode!r}; expected one of {VALID_CWD_MODES}"
            )

        prompt_mode = str(raw.get("prompt_mode") or "stdin").strip()
        if prompt_mode not in VALID_PROMPT_MODES:
            raise ValueError(
                f"Adapter {adapter_id!r} has invalid prompt_mode {prompt_mode!r}; expected one of {VALID_PROMPT_MODES}"
            )
        prompt_flag = str(raw.get("prompt_flag") or "").strip()

        output_format = str(raw.get("output_format") or "text").strip()
        if output_format not in VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Adapter {adapter_id!r} has invalid output_format {output_format!r}; "
                f"expected one of {VALID_OUTPUT_FORMATS}"
            )

        raw_env = raw.get("env")
        if raw_env is None:
            env: dict[str, str] = {}
        elif isinstance(raw_env, dict):
            env = {str(k): str(v) for k, v in raw_env.items() if str(k).strip()}
        else:
            raise ValueError(f"Adapter {adapter_id!r} field 'env' must be an object")

        raw_timeout = raw.get("timeout_ms", DEFAULT_TIMEOUT_MS)
        try:
            timeout_ms = int(raw_timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Adapter {adapter_id!r} has invalid timeout_ms {raw_timeout!r}") from exc
        if timeout_ms <= 0:
            raise ValueError(f"Adapter {adapter_id!r} timeout_ms must be > 0")

        return cls(
            id=adapter_id,
            label=label,
            kind=kind,
            binary=binary,
            binary_candidates=binary_candidates,
            default_model=default_model,
            default_args=default_args,
            model_flag=model_flag,
            cwd_flag=cwd_flag,
            cwd_mode=cwd_mode,
            prompt_mode=prompt_mode,
            prompt_flag=prompt_flag,
            output_format=output_format,
            env=env,
            timeout_ms=timeout_ms,
            source=source,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "binary": self.binary,
            "binary_candidates": list(self.binary_candidates),
            "default_model": self.default_model,
            "default_args": list(self.default_args),
            "model_flag": self.model_flag,
            "cwd_flag": self.cwd_flag,
            "cwd_mode": self.cwd_mode,
            "prompt_mode": self.prompt_mode,
            "prompt_flag": self.prompt_flag,
            "output_format": self.output_format,
            "env": dict(self.env),
            "timeout_ms": self.timeout_ms,
            "source": self.source,
        }


def _read_config_entries(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        adapters_val = raw.get("adapters")
        if adapters_val is None:
            return []
        if isinstance(adapters_val, list):
            entries = adapters_val
        elif isinstance(adapters_val, dict):
            entries = []
            for key, val in adapters_val.items():
                if isinstance(val, dict):
                    merged = dict(val)
                    merged.setdefault("id", str(key))
                    entries.append(merged)
        else:
            raise ValueError(f"Invalid 'adapters' field in {path}: expected list or object")
    else:
        raise ValueError(f"Invalid config root in {path}: expected JSON object or list")

    out: list[dict[str, Any]] = []
    for item in entries:
        if isinstance(item, dict):
            out.append(dict(item))
    return out


def _merge_adapter_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    base_env = base.get("env") if isinstance(base.get("env"), dict) else {}
    over_env = override.get("env") if isinstance(override.get("env"), dict) else None
    for k, v in override.items():
        if k in ("enabled", "disabled"):
            continue
        merged[k] = v
    if over_env is not None:
        merged["env"] = {**base_env, **over_env}
    if "cwd_flag" in override and "cwd_mode" not in override:
        merged["cwd_mode"] = "flag" if str(override.get("cwd_flag") or "").strip() else "subprocess_cwd"
    return merged


def load_adapters(
    *,
    builtin_path: Path | str | None = None,
    user_path: Path | str | None = None,
) -> dict[str, AdapterSpec]:
    """Load built-in adapters and merge user overrides/additions."""
    b_path = get_builtin_agents_config_path(builtin_path)
    u_path = get_user_agents_config_path(user_path)

    raw_map: dict[str, tuple[dict[str, Any], str]] = {}

    for entry in _read_config_entries(b_path):
        aid = str(entry.get("id") or "").strip()
        if not aid:
            continue
        if entry.get("disabled") is True or entry.get("enabled") is False:
            continue
        raw_map[aid] = (entry, "builtin")

    for entry in _read_config_entries(u_path):
        aid = str(entry.get("id") or "").strip()
        if not aid:
            continue
        if entry.get("disabled") is True or entry.get("enabled") is False:
            raw_map.pop(aid, None)
            continue
        if aid in raw_map:
            base_dict, _ = raw_map[aid]
            raw_map[aid] = (_merge_adapter_dicts(base_dict, entry), "user")
        else:
            raw_map[aid] = (entry, "user")

    specs: dict[str, AdapterSpec] = {}
    for aid, (raw_dict, source) in raw_map.items():
        specs[aid] = AdapterSpec.from_raw(raw_dict, source=source)
    return specs


def resolve_adapter_binary(
    spec: AdapterSpec,
    *,
    runtime_dir: Path | None = None,
) -> str:
    """Resolve executable path for an adapter without spawning subprocesses."""
    if spec.kind == "dsh_sdk":
        dsh_bin, _ = find_dsh_binary(runtime_dir=runtime_dir)
        if dsh_bin:
            return dsh_bin

    binary = (spec.binary or "").strip()
    if binary:
        if os.sep in binary or "/" in binary or binary.startswith("~"):
            cand = Path(binary).expanduser()
            if _is_executable_file(cand):
                return str(cand)
        else:
            found = shutil.which(binary)
            if found:
                return found

    for raw_cand in spec.binary_candidates:
        cand = Path(raw_cand).expanduser()
        if _is_executable_file(cand):
            return str(cand)

    return ""


def probe_adapter(
    spec: AdapterSpec,
    *,
    runtime_dir: Path | None = None,
    dsh_home: Path | None = None,
) -> dict[str, Any]:
    """Fast availability probe checking executable resolution without spawning subprocesses."""
    resolved = resolve_adapter_binary(spec, runtime_dir=runtime_dir)
    default_model = spec.default_model
    if spec.kind == "dsh_sdk" and not default_model:
        env_model = os.environ.get("DSH_MODEL", "").strip()
        if env_model:
            default_model = env_model
        else:
            patch_info = inspect_cordis_patch(get_dsh_home(dsh_home) / "cordis.patch.yml")
            default_model = str(patch_info.get("configured_model") or "").strip()

    return {
        "id": spec.id,
        "label": spec.label,
        "kind": spec.kind,
        "installed": bool(resolved),
        "binary": spec.binary,
        "resolved_binary": resolved,
        "default_model": default_model,
        "prompt_mode": spec.prompt_mode,
        "cwd_mode": spec.cwd_mode,
        "output_format": spec.output_format,
        "timeout_ms": spec.timeout_ms,
        "source": spec.source,
    }


def _strip_conflicting_flag(args: Sequence[str], flag_name: str) -> list[str]:
    """Remove occurrences of `--flag <val>` or `--flag=<val>` from a base arg list."""
    out: list[str] = []
    i = 0
    items = [str(a) for a in args]
    prefix = f"{flag_name}="
    while i < len(items):
        tok = items[i]
        if tok == flag_name:
            i += 1
            if i < len(items) and not items[i].startswith("-"):
                i += 1
            continue
        if tok.startswith(prefix):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _has_flag(args: Sequence[str], flag_name: str) -> bool:
    prefix = f"{flag_name}="
    for raw in args:
        tok = str(raw)
        if tok == "--":
            break
        if tok == flag_name or tok.startswith(prefix):
            return True
    return False


def extract_permission_mode(argv: Sequence[str]) -> str:
    """Deterministically extract the effective `--permission-mode` value from argv (last wins)."""
    mode = ""
    i = 0
    items = [str(a) for a in argv]
    while i < len(items):
        tok = items[i]
        if tok == "--":
            break
        if tok == "--permission-mode":
            if i + 1 < len(items) and not items[i + 1].startswith("-"):
                mode = items[i + 1].strip()
                i += 2
                continue
            i += 1
            continue
        if tok.startswith("--permission-mode="):
            mode = tok.split("=", 1)[1].strip()
        i += 1
    return mode


def extract_tools_from_argv(argv: Sequence[str]) -> list[str]:
    """Extract effective tool allowlist from `--allowedTools`/`--allowed-tools`/`--tools` flags."""
    tool_flags = ("--allowedTools", "--allowed-tools", "--tools")
    found: list[str] = []
    seen: set[str] = set()
    i = 0
    items = [str(a) for a in argv]

    def _add_raw(raw_val: str) -> None:
        for part in raw_val.split(","):
            name = part.strip()
            if name and name not in seen:
                seen.add(name)
                found.append(name)

    while i < len(items):
        tok = items[i]
        if tok == "--":
            break
        if tok in tool_flags:
            if i + 1 < len(items) and not items[i + 1].startswith("-"):
                _add_raw(items[i + 1])
                i += 2
                continue
            i += 1
            continue
        matched_eq = False
        for flag in tool_flags:
            prefix = f"{flag}="
            if tok.startswith(prefix):
                _add_raw(tok[len(prefix):])
                matched_eq = True
                break
        if matched_eq:
            i += 1
            continue
        i += 1
    return found


def build_oneshot_command(
    spec: AdapterSpec,
    *,
    resolved_binary: str,
    prompt: str,
    model: str | None = None,
    cwd: str | None = None,
    extra_args: list[str] | None = None,
) -> tuple[list[str], str | None]:
    """Build argv and optional stdin payload for a `oneshot_cli` adapter."""
    if not resolved_binary:
        raise RuntimeError(
            f"Adapter '{spec.id}' ({spec.label}) binary '{spec.binary}' was not found on PATH "
            f"or in binary_candidates={spec.binary_candidates}."
        )

    base_args = list(spec.default_args)
    if extra_args and _has_flag(extra_args, "--permission-mode"):
        base_args = _strip_conflicting_flag(base_args, "--permission-mode")

    cmd: list[str] = [resolved_binary, *base_args]

    eff_model = (model or "").strip() or spec.default_model
    if eff_model and spec.model_flag:
        cmd.extend([spec.model_flag, eff_model])

    if cwd and spec.cwd_mode == "flag" and spec.cwd_flag:
        cmd.extend([spec.cwd_flag, cwd])

    if extra_args:
        cmd.extend(str(a) for a in extra_args)

    stdin_text: str | None = None
    if spec.prompt_mode == "stdin":
        stdin_text = prompt
    elif spec.prompt_mode == "arg":
        cmd.append(prompt)
    elif spec.prompt_mode == "flag":
        if not spec.prompt_flag:
            raise ValueError(f"Adapter '{spec.id}' uses prompt_mode='flag' but has no 'prompt_flag'")
        cmd.extend([spec.prompt_flag, prompt])
    else:
        raise ValueError(f"Unsupported prompt_mode: {spec.prompt_mode!r}")

    return cmd, stdin_text


def _summarize_args_obj(raw_args: Any) -> str:
    if not raw_args:
        return ""
    parsed = raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except Exception:
            return " ".join(raw_args.strip().split())[:80]
    if isinstance(parsed, dict):
        for key in ("description", "command", "file_path", "path", "pattern", "query"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return " ".join(val.strip().split())[:80]
    return ""


def _extract_content_blocks(content: Any) -> tuple[list[str], list[dict[str, str]]]:
    texts: list[str] = []
    tools: list[dict[str, str]] = []
    if isinstance(content, str):
        if content:
            texts.append(content)
        return texts, tools
    if not isinstance(content, list):
        return texts, tools
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "").lower()
        if btype == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
        elif btype in ("tool_use", "tool_call", "tool-call"):
            name = str(block.get("name") or block.get("tool") or "tool").strip()
            summary = _summarize_args_obj(block.get("input") or block.get("arguments"))
            tools.append({"tool": name, "summary": summary})
    return texts, tools


def parse_jsonl_line(line: str) -> dict[str, Any] | None:
    """Parse a single JSONL line into extracted assistant text and/or tool calls.

    Returns None if the line is not a JSON object.
    """
    stripped = line.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    texts: list[str] = []
    tools: list[dict[str, str]] = []
    ev_type = str(obj.get("type") or obj.get("event") or "").lower()

    # dsh --profile headless --json emits reasoning/lifecycle/tool_result/session/error separately;
    # never mix those into assistant output text.
    if ev_type in ("thinking", "status", "tool_result", "session"):
        return {
            "type": ev_type,
            "texts": [],
            "tools": [],
            "raw": obj,
        }

    if ev_type == "error":
        return {
            "type": ev_type,
            "texts": [],
            "tools": [],
            "raw": obj,
        }

    if ev_type == "final" and isinstance(obj.get("text"), str):
        texts.append(obj["text"])
        return {
            "type": ev_type,
            "texts": [obj["text"]] if obj["text"] else [],
            "tools": [],
            "raw": obj,
        }

    if ev_type == "result" and isinstance(obj.get("result"), str):
        texts.append(obj["result"])

    if ev_type in ("tool_use", "tool_call", "tool/call"):
        data = obj.get("data") if isinstance(obj.get("data"), dict) else obj
        tname = str(data.get("name") or data.get("tool") or "tool").strip()
        tsum = _summarize_args_obj(data.get("input") or data.get("arguments"))
        tools.append({"tool": tname, "summary": tsum})

    msg = obj.get("message")
    if isinstance(msg, dict):
        t_parts, tc_parts = _extract_content_blocks(msg.get("content"))
        texts.extend(t_parts)
        tools.extend(tc_parts)

    item = obj.get("item")
    if isinstance(item, dict):
        itype = str(item.get("type") or "").lower()
        if itype in ("agent_message", "assistant_message", "message") and isinstance(item.get("text"), str):
            texts.append(item["text"])
        elif itype in ("command_execution", "tool_call", "mcp_tool_call"):
            tname = str(item.get("tool") or item.get("name") or itype).strip()
            tsum = _summarize_args_obj(item.get("command") or item.get("arguments") or item.get("input"))
            tools.append({"tool": tname, "summary": tsum})

    delta = obj.get("delta")
    if isinstance(delta, dict) and isinstance(delta.get("text"), str):
        texts.append(delta["text"])

    if not texts and not tools:
        if isinstance(obj.get("text"), str) and obj["text"]:
            texts.append(obj["text"])
        elif isinstance(obj.get("content"), (str, list)):
            t_parts, tc_parts = _extract_content_blocks(obj.get("content"))
            texts.extend(t_parts)
            tools.extend(tc_parts)

    return {
        "type": ev_type,
        "texts": [t for t in texts if t],
        "tools": tools,
        "raw": obj,
    }


def parse_jsonl_output(raw_stdout: str) -> dict[str, Any]:
    """Parse JSONL stdout into final assistant text, tool calls, and normalized events."""
    final_event_texts: list[str] = []
    has_final_event = False
    result_texts: list[str] = []
    assistant_texts: list[str] = []
    error_texts: list[str] = []
    tool_calls: list[dict[str, str]] = []
    events: list[dict[str, Any]] = []
    parsed_any = False
    step = 0

    for line in (raw_stdout or "").splitlines():
        parsed = parse_jsonl_line(line)
        if parsed is None:
            continue
        parsed_any = True
        ev_type = parsed["type"]
        raw_obj = parsed["raw"]
        now_iso = _utc_now_iso()

        if ev_type == "error":
            err_msg = raw_obj.get("message")
            if isinstance(err_msg, str) and err_msg.strip():
                error_texts.append(err_msg.strip())
            continue

        if ev_type == "final" and isinstance(raw_obj.get("text"), str):
            has_final_event = True
            final_event_texts.append(raw_obj["text"])
            if raw_obj["text"]:
                step += 1
                events.append(
                    {
                        "step": step,
                        "time": now_iso,
                        "kind": "agent",
                        "tools": [],
                        "text": raw_obj["text"][:600],
                    }
                )
            continue

        for tc in parsed["tools"]:
            step += 1
            tool_calls.append(tc)
            tname = tc["tool"]
            tsum = tc["summary"]
            events.append(
                {
                    "step": step,
                    "time": now_iso,
                    "kind": "tool",
                    "tools": [tname],
                    "text": f"{tname}: {tsum}" if tsum else f"调用工具: {tname}",
                }
            )

        for txt in parsed["texts"]:
            if ev_type == "result":
                result_texts.append(txt)
            else:
                assistant_texts.append(txt)
            step += 1
            events.append(
                {
                    "step": step,
                    "time": now_iso,
                    "kind": "agent",
                    "tools": [],
                    "text": txt[:600],
                }
            )

    if not parsed_any:
        final_text = (raw_stdout or "").strip()
    elif has_final_event:
        final_text = final_event_texts[-1].strip()
    elif result_texts:
        final_text = result_texts[-1].strip()
    elif assistant_texts:
        final_text = "\n".join(assistant_texts).strip()
    else:
        final_text = ""

    return {
        "text": final_text,
        "tool_calls": tool_calls,
        "events": events[-24:],
        "error": error_texts[-1] if error_texts else "",
    }
