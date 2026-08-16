"""Machine-issued grounding.

A model proposes predicates. This module evaluates them. There is no code path
in this file where model output becomes a verdict -- the model's expectation is
recorded and then overridden by what the check actually returned.

`Error` is never a soft pass. A predicate that blew up produced no evidence
about the world, and "no evidence" is not "no problem".
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from kernel import window as window_mod
from kernel.types import Claim

PASS = "pass"
FAIL = "fail"
ERROR = "error"
NONBINDING = "nonbinding"


@dataclass(frozen=True)
class Verdict:
    """The machine's answer. `expected` records what the model thought.

    Keeping the model's expectation next to the machine's result is deliberate:
    the disagreement is itself a measurement, and burying it would make the
    override invisible.
    """

    status: str
    detail: str
    predicate: Mapping[str, Any] | None = None
    observed: Any = None
    expected: Any = None

    @property
    def is_pass(self) -> bool:
        return self.status == PASS

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "detail": self.detail,
            "predicate": dict(self.predicate) if self.predicate else None,
            "observed": self.observed,
            "expected": self.expected,
        }


@dataclass(frozen=True)
class Hit:
    source_id: str
    relpath: str
    line: int
    text: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "relpath": self.relpath,
            "line": self.line,
            "text": self.text,
        }


@dataclass(frozen=True)
class GroundedClaim:
    """A claim plus the verdict a machine issued about it.

    `dependencies` is what the verdict rests on, and is what drift invalidates.
    For an absence claim it is *every* source in the window, not the (empty)
    cited set -- otherwise nothing could ever falsify a negative.
    """

    claim: Claim
    verdict: Verdict
    dependencies: tuple[str, ...] = ()
    scope: Mapping[str, Any] | None = None
    statement: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.claim.kind,
            "statement": self.statement or self.claim.statement,
            "source_ids": list(self.claim.source_ids),
            "verdict": self.verdict.as_dict(),
            "dependencies": list(self.dependencies),
            "scope": dict(self.scope) if self.scope else None,
        }


# --------------------------------------------------------------------------
# Window scanning
# --------------------------------------------------------------------------


def _decode(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def scan_window(
    window_dir: str | os.PathLike[str],
    pattern: str,
    *,
    manifest: Mapping[str, Any] | None = None,
    source_ids: Sequence[str] | None = None,
) -> list[Hit]:
    """Scan every projected source (or a named subset) for `pattern`.

    The default is the whole window. A negative claim that scanned only the
    sources the model chose to cite would be a negative about the model's
    attention, not about the window.
    """
    manifest = manifest if manifest is not None else window_mod.read_manifest(window_dir)
    compiled = re.compile(pattern)
    wanted = set(source_ids) if source_ids is not None else None

    hits: list[Hit] = []
    for entry in window_mod.sources(manifest):
        if wanted is not None and entry["source_id"] not in wanted:
            continue
        path = window_mod.projected_path(window_dir, entry)
        if not path.is_file():
            continue
        for number, line in enumerate(_decode(path).splitlines(), start=1):
            if compiled.search(line):
                hits.append(
                    Hit(
                        source_id=entry["source_id"],
                        relpath=entry["relpath"],
                        line=number,
                        text=line.rstrip(),
                    )
                )
    return hits


# --------------------------------------------------------------------------
# Predicate allowlist
# --------------------------------------------------------------------------


class PredicateError(Exception):
    """The predicate could not be evaluated. Not a pass."""


def _require(spec: Mapping[str, Any], key: str) -> Any:
    if key not in spec:
        raise PredicateError(f"predicate is missing required field {key!r}")
    return spec[key]


def _entry(manifest: Mapping[str, Any], source_id: str) -> Mapping[str, Any]:
    entry = window_mod.entry_for(manifest, source_id)
    if entry is None:
        raise PredicateError(f"source_id {source_id!r} is not in this window")
    return entry


def _text(window_dir: Path, manifest: Mapping[str, Any], source_id: str) -> str:
    entry = _entry(manifest, source_id)
    path = window_mod.projected_path(window_dir, entry)
    if not path.is_file():
        raise PredicateError(f"projected source {entry['relpath']!r} is missing")
    return _decode(path)


def _p_sha256_equals(spec, window_dir, manifest):
    source_id = _require(spec, "source_id")
    entry = _entry(manifest, source_id)
    path = window_mod.projected_path(window_dir, entry)
    if not path.is_file():
        raise PredicateError(f"projected source {entry['relpath']!r} is missing")
    return window_mod.digest_file(path), _require(spec, "value")


def _p_exists_in_window(spec, window_dir, manifest):
    if "source_id" in spec:
        observed = window_mod.entry_for(manifest, spec["source_id"]) is not None
    elif "relpath" in spec:
        observed = spec["relpath"] in window_mod.relpaths(manifest)
    else:
        raise PredicateError("exists_in_window needs source_id or relpath")
    return observed, bool(spec.get("value", True))


def _p_line_count_equals(spec, window_dir, manifest):
    text = _text(window_dir, manifest, _require(spec, "source_id"))
    return len(text.splitlines()), _require(spec, "value")


def _p_match_count_equals(spec, window_dir, manifest):
    pattern = _require(spec, "pattern")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise PredicateError(f"pattern is not a valid regex: {exc}") from exc
    source_id = spec.get("source_id")
    hits = scan_window(
        window_dir,
        pattern,
        manifest=manifest,
        source_ids=[source_id] if source_id else None,
    )
    return len(hits), _require(spec, "value")


def _p_csv_rowcount_equals(spec, window_dir, manifest):
    text = _text(window_dir, manifest, _require(spec, "source_id"))
    rows = list(csv.reader(io.StringIO(text)))
    if spec.get("header", True) and rows:
        rows = rows[1:]
    return len(rows), _require(spec, "value")


def _p_csv_column_sum_equals(spec, window_dir, manifest):
    text = _text(window_dir, manifest, _require(spec, "source_id"))
    column = _require(spec, "column")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None or column not in reader.fieldnames:
        raise PredicateError(f"column {column!r} is not present")
    total = 0.0
    for row in reader:
        raw = (row.get(column) or "").strip()
        if not raw:
            continue
        try:
            total += float(raw)
        except ValueError as exc:
            raise PredicateError(f"column {column!r} holds non-numeric {raw!r}") from exc
    if total == int(total):
        total = int(total)
    return total, _require(spec, "value")


def _p_json_field_equals(spec, window_dir, manifest):
    text = _text(window_dir, manifest, _require(spec, "source_id"))
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PredicateError(f"source is not JSON: {exc}") from exc
    node: Any = document
    for part in str(_require(spec, "path")).split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise PredicateError(f"path {spec['path']!r} does not resolve")
    return node, _require(spec, "value")


PREDICATES: Mapping[str, Callable[..., tuple[Any, Any]]] = {
    "sha256_equals": _p_sha256_equals,
    "exists_in_window": _p_exists_in_window,
    "line_count_equals": _p_line_count_equals,
    "match_count_equals": _p_match_count_equals,
    "csv_rowcount_equals": _p_csv_rowcount_equals,
    "csv_column_sum_equals": _p_csv_column_sum_equals,
    "json_field_equals": _p_json_field_equals,
}


def evaluate_predicate(
    spec: Mapping[str, Any],
    window_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
) -> Verdict:
    """Run one allowlisted predicate against a window.

    Anything that is not in the allowlist, and anything that raises, is
    `ERROR`. Neither degrades into a pass, and a caller that treats `ERROR` as
    "probably fine" has removed the reason this module exists.
    """
    window_dir = Path(os.path.abspath(os.fspath(window_dir)))
    manifest = manifest if manifest is not None else window_mod.read_manifest(window_dir)

    name = spec.get("name") if isinstance(spec, Mapping) else None
    if not isinstance(name, str) or name not in PREDICATES:
        return Verdict(
            status=ERROR,
            detail=f"predicate {name!r} is not in the allowlist {sorted(PREDICATES)}",
            predicate=dict(spec) if isinstance(spec, Mapping) else None,
        )

    try:
        observed, expected = PREDICATES[name](spec, window_dir, manifest)
    except PredicateError as exc:
        return Verdict(status=ERROR, detail=str(exc), predicate=dict(spec))
    except Exception as exc:  # a predicate that crashed measured nothing
        return Verdict(
            status=ERROR,
            detail=f"{type(exc).__name__}: {exc}",
            predicate=dict(spec),
        )

    if observed == expected:
        return Verdict(
            status=PASS,
            detail=f"{name}: observed {observed!r}",
            predicate=dict(spec),
            observed=observed,
            expected=expected,
        )
    return Verdict(
        status=FAIL,
        detail=f"{name}: observed {observed!r}, claim said {expected!r}",
        predicate=dict(spec),
        observed=observed,
        expected=expected,
    )


# --------------------------------------------------------------------------
# Claim grounding
# --------------------------------------------------------------------------


def ground_claim(
    claim: Claim,
    window_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None = None,
) -> GroundedClaim:
    """Issue a machine verdict for one claim."""
    window_dir = Path(os.path.abspath(os.fspath(window_dir)))
    manifest = manifest if manifest is not None else window_mod.read_manifest(window_dir)
    all_ids = window_mod.source_ids(manifest)

    if claim.kind == "nonmechanizable":
        return GroundedClaim(
            claim=claim,
            verdict=Verdict(
                status=NONBINDING,
                detail="judgment the model stands behind; no check settles it",
            ),
            dependencies=tuple(claim.source_ids),
            statement=claim.statement,
        )

    if claim.kind == "cited":
        if not claim.source_ids:
            return GroundedClaim(
                claim=claim,
                verdict=Verdict(status=FAIL, detail="cited claim names no source_ids"),
                statement=claim.statement,
            )
        unknown = [sid for sid in claim.source_ids if window_mod.entry_for(manifest, sid) is None]
        if unknown:
            return GroundedClaim(
                claim=claim,
                verdict=Verdict(
                    status=FAIL,
                    detail=f"citation to source_ids not in this window: {unknown}",
                ),
                dependencies=tuple(claim.source_ids),
                statement=claim.statement,
            )
        for sid in claim.source_ids:
            entry = _entry(manifest, sid)
            path = window_mod.projected_path(window_dir, entry)
            if not path.is_file() or window_mod.digest_file(path) != entry["sha256"]:
                return GroundedClaim(
                    claim=claim,
                    verdict=Verdict(
                        status=ERROR,
                        detail=(
                            f"projected copy of {entry['relpath']!r} no longer matches the "
                            "manifest; the projection is broken, so nothing was measured"
                        ),
                    ),
                    dependencies=tuple(claim.source_ids),
                    statement=claim.statement,
                )
        return GroundedClaim(
            claim=claim,
            verdict=Verdict(
                status=PASS,
                detail=f"citations re-hashed against the manifest: {list(claim.source_ids)}",
            ),
            dependencies=tuple(claim.source_ids),
            statement=claim.statement,
        )

    if claim.kind == "predicate":
        spec = claim.predicate or {}
        verdict = evaluate_predicate(spec, window_dir, manifest)
        named = spec.get("source_id")
        dependencies = tuple(claim.source_ids) or ((named,) if named else all_ids)
        return GroundedClaim(
            claim=claim,
            verdict=verdict,
            dependencies=dependencies,
            statement=claim.statement,
        )

    # absence
    pattern = claim.pattern
    scope = {
        "window_id": manifest.get("window_id"),
        "relpaths": list(window_mod.relpaths(manifest)),
    }
    if pattern is None:
        return GroundedClaim(
            claim=claim,
            verdict=Verdict(
                status=NONBINDING,
                detail=(
                    "absence claim carries no predicate.pattern; nothing could falsify it, "
                    "so it is not a verdict"
                ),
            ),
            # Still the whole window: a patternless absence that later acquires
            # a pattern must not inherit an empty dependency set.
            dependencies=all_ids,
            scope=scope,
            statement=claim.statement,
        )

    try:
        re.compile(pattern)
    except re.error as exc:
        return GroundedClaim(
            claim=claim,
            verdict=Verdict(status=ERROR, detail=f"absence pattern is not a valid regex: {exc}"),
            dependencies=all_ids,
            scope=scope,
            statement=claim.statement,
        )

    hits = scan_window(window_dir, pattern, manifest=manifest)
    scoped = f"{claim.statement} [scope: window {scope['window_id']} = {scope['relpaths']}]"

    if hits:
        return GroundedClaim(
            claim=claim,
            verdict=Verdict(
                status=FAIL,
                detail=f"pattern {pattern!r} matched {len(hits)} line(s) in the window",
                predicate={"name": "absence", "pattern": pattern},
                observed=[hit.as_dict() for hit in hits],
                expected=0,
            ),
            dependencies=all_ids,
            scope=scope,
            statement=scoped,
        )

    return GroundedClaim(
        claim=claim,
        verdict=Verdict(
            status=PASS,
            detail=(
                f"pattern {pattern!r} matched nothing across all "
                f"{len(all_ids)} projected source(s)"
            ),
            predicate={"name": "absence", "pattern": pattern},
            observed=0,
            expected=0,
        ),
        # Every source in the window. Not the cited set, which for an absence
        # claim is empty -- with an empty dependency set, drift in the one file
        # that would falsify the negative could never invalidate it.
        dependencies=all_ids,
        scope=scope,
        statement=scoped,
    )
