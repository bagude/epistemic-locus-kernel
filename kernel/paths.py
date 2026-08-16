"""Realpath containment and symlink detection.

One rule, applied everywhere: **resolve before you check**. A containment test
against an unresolved path tests a string, not a location. `window/../../etc`
is inside `window/` as a string and outside it as a place.

Two mechanisms guard the same escape and neither is redundant:

* `materialize` refuses a symlinked source, so a link never enters a window.
* the read guard re-resolves at read time, so a link that appears afterwards
  is still refused.

Do not optimise one of those away. The first is a property of the projection,
the second a property of the read; a window can be correct at materialization
and wrong three seconds later.
"""

from __future__ import annotations

import os
from pathlib import Path


class ContainmentError(Exception):
    """A path resolved outside the root it was required to be inside."""


class SymlinkRefused(Exception):
    """A path traverses a symlink where links are not admissible."""


def resolve(path: str | os.PathLike[str]) -> Path:
    """Fully resolve `path`, including non-existent tails.

    `os.path.realpath` is used rather than `Path.resolve(strict=True)` because
    containment must be decidable for paths that do not exist yet -- a read of
    a file that is absent must still be denied for being *outside*, not merely
    reported as missing. Leaking "does not exist" for out-of-window paths would
    make the permitted region searchable.
    """
    return Path(os.path.realpath(os.fspath(path)))


def contains(root: str | os.PathLike[str], target: str | os.PathLike[str]) -> bool:
    """True iff `target` resolves to `root` itself or somewhere beneath it."""
    resolved_root = resolve(root)
    resolved_target = resolve(target)
    if resolved_target == resolved_root:
        return True
    return resolved_root in resolved_target.parents


def assert_contained(
    root: str | os.PathLike[str],
    target: str | os.PathLike[str],
    what: str = "path",
) -> Path:
    """Return the resolved target, or raise `ContainmentError`."""
    resolved_target = resolve(target)
    if not contains(root, target):
        raise ContainmentError(
            f"{what} {os.fspath(target)!r} resolves to {resolved_target} "
            f"which is outside {resolve(root)}"
        )
    return resolved_target


def symlink_components(
    path: str | os.PathLike[str],
    stop_at: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Every component of `path` that is itself a symlink.

    Walks downward from `stop_at` (exclusive) when given, so that a symlink
    somewhere above the sandbox root -- which the harness does not own and
    cannot be held responsible for -- is not reported as an escape from within
    it. With no `stop_at`, walks from the filesystem root.
    """
    target = Path(os.path.abspath(os.fspath(path)))
    boundary = Path(os.path.abspath(os.fspath(stop_at))) if stop_at is not None else None

    found: list[Path] = []
    parts = [target, *target.parents]
    for candidate in reversed(parts):
        if boundary is not None:
            if candidate == boundary:
                found.clear()
                continue
            if boundary not in candidate.parents:
                continue
        if candidate.is_symlink():
            found.append(candidate)
    return found


def has_symlink_component(
    path: str | os.PathLike[str],
    stop_at: str | os.PathLike[str] | None = None,
) -> bool:
    return bool(symlink_components(path, stop_at))


def refuse_symlinks(
    path: str | os.PathLike[str],
    stop_at: str | os.PathLike[str] | None = None,
    what: str = "path",
) -> Path:
    """Raise `SymlinkRefused` if any component of `path` is a link."""
    links = symlink_components(path, stop_at)
    if links:
        raise SymlinkRefused(
            f"{what} {os.fspath(path)!r} traverses symlink(s): "
            + ", ".join(str(link) for link in links)
        )
    return Path(os.path.abspath(os.fspath(path)))
