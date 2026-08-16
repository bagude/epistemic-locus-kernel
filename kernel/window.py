"""Window materialization, manifests, projection verification, and drift.

A window is a *frozen copy* of the sources selected for one locus, plus a
manifest naming each with a stable `source_id` and its `sha256`.

Projection is a copy, never a link. That is what makes a past window immutable:
an edit to a live source after materialization shows up as **drift** -- a fact
about the world moving on -- and never as a rewritten past window. A locus that
concluded something last week concluded it about the bytes it actually saw.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kernel.paths import (
    ContainmentError,
    SymlinkRefused,
    assert_contained,
    refuse_symlinks,
    resolve,
)

MANIFEST_NAME = "window.json"

# Projected files are made read-only. This is hygiene, not the containment
# argument -- the containment argument is that the locus class owns no write
# tool at all. See README "Not claimed".
_FROZEN_MODE = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


class MaterializationError(Exception):
    """A source could not be lawfully projected."""


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def digest_file(path: str | os.PathLike[str]) -> str:
    with open(path, "rb") as handle:
        return digest_bytes(handle.read())


@dataclass(frozen=True)
class SourceEntry:
    source_id: str
    relpath: str
    sha256: str
    bytes_: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "relpath": self.relpath,
            "sha256": self.sha256,
            "bytes": self.bytes_,
        }


def _window_id(entries: Sequence[SourceEntry]) -> str:
    """Content-address the window over (relpath, sha256), sorted.

    Deterministic and order-independent, so two loci given the same bytes get
    the same window id and a fold can tell `W_A == W_B` from `W_A != W_B`
    without consulting a model.
    """
    material = "\n".join(
        f"{entry.relpath} {entry.sha256}" for entry in sorted(entries, key=lambda e: e.relpath)
    )
    return "W-" + digest_bytes(material.encode("utf-8"))[:16]


def materialize(
    source_root: str | os.PathLike[str],
    relpaths: Iterable[str],
    window_dir: str | os.PathLike[str],
    *,
    id_prefix: str = "S",
) -> dict[str, Any]:
    """Copy `relpaths` out of `source_root` into `window_dir` and write a manifest.

    Refuses, rather than resolves, a symlinked source: a link is an invitation
    to widen the window after the selection decision was made. The read guard
    checks again at read time regardless.
    """
    root = resolve(source_root)
    target_dir = Path(os.path.abspath(os.fspath(window_dir)))
    target_dir.mkdir(parents=True, exist_ok=True)

    ordered = sorted(dict.fromkeys(relpaths))
    entries: list[SourceEntry] = []

    for index, relpath in enumerate(ordered, start=1):
        if os.path.isabs(relpath):
            raise MaterializationError(f"source must be root-relative, got {relpath!r}")
        candidate = root / relpath

        try:
            refuse_symlinks(candidate, stop_at=root, what="source")
        except SymlinkRefused as exc:
            raise MaterializationError(str(exc)) from exc

        try:
            resolved = assert_contained(root, candidate, what="source")
        except ContainmentError as exc:
            raise MaterializationError(str(exc)) from exc

        if not resolved.is_file():
            raise MaterializationError(f"source {relpath!r} is not a regular file")

        payload = resolved.read_bytes()
        destination = target_dir / relpath
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.chmod(stat.S_IWUSR | stat.S_IRUSR)
        destination.write_bytes(payload)
        destination.chmod(_FROZEN_MODE)

        entries.append(
            SourceEntry(
                source_id=f"{id_prefix}{index}",
                relpath=relpath,
                sha256=digest_bytes(payload),
                bytes_=len(payload),
            )
        )

    manifest = {
        "window_id": _window_id(entries),
        "source_root": str(root),
        "sources": [entry.as_dict() for entry in entries],
    }
    write_manifest(target_dir, manifest)
    return manifest


def write_manifest(window_dir: str | os.PathLike[str], manifest: Mapping[str, Any]) -> Path:
    path = Path(os.path.abspath(os.fspath(window_dir))) / MANIFEST_NAME
    if path.exists():
        path.chmod(stat.S_IWUSR | stat.S_IRUSR)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path.chmod(_FROZEN_MODE)
    return path


def read_manifest(window_dir: str | os.PathLike[str]) -> dict[str, Any]:
    path = Path(os.path.abspath(os.fspath(window_dir))) / MANIFEST_NAME
    if not path.is_file():
        raise MaterializationError(f"no {MANIFEST_NAME} in {window_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def sources(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(manifest.get("sources", []))


def source_ids(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Every source id in the window.

    Absence claims depend on all of them -- see `kernel.ground.ground_claim`.
    """
    return tuple(entry["source_id"] for entry in sources(manifest))


def relpaths(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(entry["relpath"] for entry in sources(manifest))


def entry_for(manifest: Mapping[str, Any], source_id: str) -> dict[str, Any] | None:
    for entry in sources(manifest):
        if entry["source_id"] == source_id:
            return entry
    return None


def projected_path(window_dir: str | os.PathLike[str], entry: Mapping[str, Any]) -> Path:
    return Path(os.path.abspath(os.fspath(window_dir))) / entry["relpath"]


def verify_projection(window_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Re-hash the projected copies against the manifest.

    Returns one record per divergence; an empty list means the frozen copy is
    still the copy that was frozen.
    """
    manifest = read_manifest(window_dir)
    divergences: list[dict[str, Any]] = []
    for entry in sources(manifest):
        path = projected_path(window_dir, entry)
        if not path.is_file():
            divergences.append(
                {"source_id": entry["source_id"], "relpath": entry["relpath"], "state": "missing"}
            )
            continue
        actual = digest_file(path)
        if actual != entry["sha256"]:
            divergences.append(
                {
                    "source_id": entry["source_id"],
                    "relpath": entry["relpath"],
                    "state": "modified",
                    "manifest_sha256": entry["sha256"],
                    "actual_sha256": actual,
                }
            )
    return divergences


def drifted_sources(
    window_dir: str | os.PathLike[str],
    source_root: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Sources whose *live* bytes no longer match what this window froze.

    This is the mechanical half of staleness. It reads manifests and files; no
    model is consulted, and nothing about the window is rewritten. A caller
    that finds drift is expected to stale the dependent state entries -- see
    the trap note in CLAUDE.md: `mark_stale` existing is not the same as it
    being called.
    """
    manifest = read_manifest(window_dir)
    root = resolve(source_root if source_root is not None else manifest["source_root"])

    drifted: list[dict[str, Any]] = []
    for entry in sources(manifest):
        live = root / entry["relpath"]
        if not live.is_file():
            drifted.append(
                {
                    "source_id": entry["source_id"],
                    "relpath": entry["relpath"],
                    "state": "removed",
                    "window_sha256": entry["sha256"],
                    "live_sha256": None,
                }
            )
            continue
        actual = digest_file(live)
        if actual != entry["sha256"]:
            drifted.append(
                {
                    "source_id": entry["source_id"],
                    "relpath": entry["relpath"],
                    "state": "edited",
                    "window_sha256": entry["sha256"],
                    "live_sha256": actual,
                }
            )
    return drifted
