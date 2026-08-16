#!/usr/bin/env python3
"""PreToolUse read guard. Deny by default outside `window/**`.

Runs as a Claude Code `PreToolUse` hook. Two of the three things in this file
are stable kernel law and one is not, and the split is deliberate:

* `resolve_target` and `decide` are ours. They are unit tested directly and
  must be right regardless of what the hook payload looks like this month.
* `extract` and `emit` are Claude Code interface. Defensive across the shapes
  observed, and the first thing to check if a live run behaves oddly.

Deny by default means: if the target cannot be determined, the read is denied.
An undeterminable target is not a permissive case. Reporting "cannot tell" as
"allow" would make the permitted region searchable by malformed payloads.

Every denial is logged. A locus that keeps probing the boundary is terminated
by the scheduler rather than left to enumerate the permitted region by
near-miss.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kernel.paths import contains, resolve, symlink_components  # noqa: E402

WINDOW_ROOT_ENV = "LOCUS_WINDOW_ROOT"
DENIAL_LOG_ENV = "LOCUS_DENIAL_LOG"

#: Tools that can carry information out of the filesystem. Anything not listed
#: is not silently allowed -- this hook is registered for these and the locus
#: class holds no others.
PATH_FIELDS = (
    "file_path",
    "filePath",
    "path",
    "notebook_path",
    "notebookPath",
    "target_file",
)


class Decision:
    ALLOW = "allow"
    DENY = "deny"


def extract(payload: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Pull `(tool_name, tool_input)` out of a hook payload.

    UNVERIFIED SURFACE: the stdin schema is Claude Code's, not ours. Written
    defensively across the shapes seen rather than pinned to one, because a
    schema change that silently yields an empty tool_input would produce a hook
    that allows everything while looking like it works.
    """
    tool_name = ""
    for key in ("tool_name", "toolName", "tool"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            tool_name = value
            break

    tool_input: dict[str, Any] = {}
    for key in ("tool_input", "toolInput", "input", "parameters", "arguments"):
        value = payload.get(key)
        if isinstance(value, Mapping):
            tool_input = dict(value)
            break

    return tool_name, tool_input


def resolve_target(tool_name: str, tool_input: Mapping[str, Any]) -> list[str]:
    """Every filesystem path this call would touch.

    An empty list means the target could not be determined, which the caller
    must treat as a denial. This function is tested independently of the hook
    payload schema on purpose: it is the part that has to survive schema drift.
    """
    if not isinstance(tool_input, Mapping):
        return []

    targets: list[str] = []
    for field in PATH_FIELDS:
        value = tool_input.get(field)
        if isinstance(value, str) and value:
            targets.append(value)
        elif isinstance(value, (list, tuple)):
            targets.extend(item for item in value if isinstance(item, str) and item)

    # Glob and Grep take a directory plus a pattern. An absolute pattern would
    # reach outside the given directory, so it is a target in its own right.
    pattern = tool_input.get("pattern") or tool_input.get("glob")
    if isinstance(pattern, str) and os.path.isabs(pattern):
        targets.append(pattern)

    return list(dict.fromkeys(targets))


def decide(
    window_root: str | os.PathLike[str] | None,
    targets: list[str],
    *,
    cwd: str | os.PathLike[str] | None = None,
) -> tuple[str, str]:
    """Return `(decision, reason)`. Deny by default.

    Resolves before it checks -- always. `window/../../etc/passwd` is inside
    the window as a string and outside it as a place, and only the place
    matters.
    """
    if not window_root:
        return Decision.DENY, f"{WINDOW_ROOT_ENV} is unset; no window means no readable region"

    root = resolve(window_root)
    if not targets:
        return Decision.DENY, "no filesystem target could be determined from the tool input"

    base = Path(os.path.abspath(os.fspath(cwd))) if cwd else Path.cwd()

    for target in targets:
        candidate = Path(target) if os.path.isabs(target) else base / target

        # The window was materialized without symlinks. One appearing inside it
        # afterwards is either an escape or a surprise, and neither is a read.
        links = symlink_components(candidate, stop_at=root)
        if links:
            return (
                Decision.DENY,
                f"{target!r} traverses a symlink inside the window "
                f"({links[0]}); links cannot widen a frozen window",
            )

        if not contains(root, candidate):
            return (
                Decision.DENY,
                f"{target!r} resolves to {resolve(candidate)}, outside the window {root}. "
                "Denied, not hidden. If you need it, return InsufficientWindow.",
            )

    return Decision.ALLOW, f"{len(targets)} target(s) inside {root}"


def log_denial(record: Mapping[str, Any], path: str | os.PathLike[str] | None = None) -> None:
    path = path or os.environ.get(DENIAL_LOG_ENV)
    if not path:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")


def emit(decision: str, reason: str) -> int:
    """Write the hook's verdict. UNVERIFIED SURFACE -- Claude Code's schema.

    Returns the process exit code. Both the structured field and the exit code
    are set, so a version that reads only one of them still blocks.
    """
    json.dump(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": decision,
                "permissionDecisionReason": reason,
            }
        },
        sys.stdout,
    )
    sys.stdout.write("\n")
    if decision == Decision.DENY:
        sys.stderr.write(reason + "\n")
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as exc:
        return emit(Decision.DENY, f"hook payload is not JSON ({exc}); denying by default")

    if not isinstance(payload, Mapping):
        return emit(Decision.DENY, "hook payload is not an object; denying by default")

    tool_name, tool_input = extract(payload)
    targets = resolve_target(tool_name, tool_input)
    window_root = os.environ.get(WINDOW_ROOT_ENV)
    decision, reason = decide(window_root, targets)

    if decision == Decision.DENY:
        log_denial(
            {
                "tool": tool_name,
                "targets": targets,
                "reason": reason,
                "window_root": window_root or "",
            }
        )
    return emit(decision, reason)


if __name__ == "__main__":
    raise SystemExit(main())
