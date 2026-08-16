"""Composition. `C(S, O_1..O_n) -> S'`.

A fold is a locus whose window is made of other loci's artifacts: same
`materialize`, same read guard, same sum type -- only the source root changes.

The mechanical layer runs first, as a program. It reads manifests and projected
bytes and issues verdicts; a model sees only the residue. This ordering is the
whole design. A composer that runs a model over seven branch summaries is an
averager: it will merge two truthfully window-scoped negatives into one
repository-wide negative and sound more confident for having done so.

At a fold `Answer` is not an admissible return. Given the option to answer, a
composer reconciles; the job is to discriminate.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kernel import ground as ground_mod
from kernel import window as window_mod
from kernel.locus import RESULT_NAME, WINDOW_DIRNAME, LocusResult
from kernel.state import BINDING, STALE, State, qualify
from kernel.types import (
    Ambiguity,
    Answer,
    CannotMechanize,
    Contradiction,
    InsufficientWindow,
    Outcome,
    ParseError,
    PredicateProposal,
    kind_of,
    parse_outcome,
)

MANIFEST_NAME = window_mod.MANIFEST_NAME

#: Given `Answer`, a composer reconciles. Withholding it is what forces the
#: fold to name the disagreement instead of splitting the difference.
FOLD_ADMISSIBLE_KINDS = ("Contradiction", "Ambiguity", "PredicateProposal")


class FoldError(Exception):
    """The fold window is not a lawful fold window."""


class Inadmissible(ParseError):
    """An outcome kind that a fold may not return."""


# --------------------------------------------------------------------------
# Branch collection
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Branch:
    locus_id: str
    outcome: Outcome
    manifest: Mapping[str, Any]
    window_dir: Path | None = None

    @property
    def window_id(self) -> str:
        return self.manifest.get("window_id", "")

    @property
    def relpaths(self) -> tuple[str, ...]:
        return window_mod.relpaths(self.manifest)

    def sha_by_relpath(self) -> dict[str, str]:
        return {entry["relpath"]: entry["sha256"] for entry in window_mod.sources(self.manifest)}

    def source_id_for(self, relpath: str) -> str | None:
        for entry in window_mod.sources(self.manifest):
            if entry["relpath"] == relpath:
                return entry["source_id"]
        return None

    def claims(self, kind: str | None = None):
        if not isinstance(self.outcome, Answer):
            return []
        return [c for c in self.outcome.claims if kind is None or c.kind == kind]


def build_fold_window(
    fold_sandbox: str | os.PathLike[str],
    branch_results: Sequence[LocusResult],
) -> Path:
    """Project branch artifacts into a fold's window.

    Each branch contributes `result.json`, `window.json`, and its projected
    `window/` subtree. The manifest is not optional and it is not argument: it
    is the evidence that lets the fold see `W_A != W_B`. Without it the fold
    merges two window-scoped negatives into a repository-wide one and has no
    way to notice.
    """
    fold_window = Path(os.path.abspath(os.fspath(fold_sandbox))) / WINDOW_DIRNAME
    if fold_window.exists():
        shutil.rmtree(fold_window)
    fold_window.mkdir(parents=True)

    for result in branch_results:
        target = fold_window / result.locus_id
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result.sandbox / RESULT_NAME, target / RESULT_NAME)
        shutil.copyfile(result.window_dir / MANIFEST_NAME, target / MANIFEST_NAME)
        shutil.copytree(result.window_dir, target / WINDOW_DIRNAME, dirs_exist_ok=True)
    return fold_window


def collect_branches(fold_window_dir: str | os.PathLike[str]) -> list[Branch]:
    """Read every branch out of a fold window.

    A branch directory carrying `result.json` but no `window.json` is refused,
    not degraded. A result whose window is unknown cannot be composed -- its
    negatives have no scope, and a scopeless negative is a global one.
    """
    root = Path(os.path.abspath(os.fspath(fold_window_dir)))
    if not root.is_dir():
        raise FoldError(f"fold window {root} does not exist")

    branches: list[Branch] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        result_path = entry / RESULT_NAME
        manifest_path = entry / MANIFEST_NAME
        if not result_path.is_file():
            continue
        if not manifest_path.is_file():
            raise FoldError(
                f"branch {entry.name!r} has {RESULT_NAME} but no {MANIFEST_NAME}; "
                "without the manifest the fold cannot see which window the result is about"
            )
        outcome = parse_outcome(result_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        projected = entry / WINDOW_DIRNAME
        branches.append(
            Branch(
                locus_id=entry.name,
                outcome=outcome,
                manifest=manifest,
                window_dir=projected if projected.is_dir() else None,
            )
        )
    return branches


# --------------------------------------------------------------------------
# Residue
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldResidue:
    """What a model is allowed to see, and what the machine already settled."""

    contradictions: tuple[dict[str, Any], ...] = ()
    absence_unions: tuple[dict[str, Any], ...] = ()
    nonbinding: tuple[dict[str, Any], ...] = ()
    open_questions: tuple[dict[str, Any], ...] = ()
    staled_entries: tuple[str, ...] = ()
    invalidated_entries: tuple[str, ...] = ()
    branch_windows: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "contradictions": [dict(c) for c in self.contradictions],
            "absence_unions": [dict(u) for u in self.absence_unions],
            "nonbinding": [dict(n) for n in self.nonbinding],
            "open_questions": [dict(q) for q in self.open_questions],
            "staled_entries": list(self.staled_entries),
            "invalidated_entries": list(self.invalidated_entries),
            "branch_windows": [dict(w) for w in self.branch_windows],
        }

    def is_empty(self) -> bool:
        return not (
            self.contradictions or self.absence_unions or self.nonbinding or self.open_questions
        )


# --------------------------------------------------------------------------
# Mechanical checks
# --------------------------------------------------------------------------


def divergent_evidence(branches: Sequence[Branch]) -> list[dict[str, Any]]:
    """Same relpath, different sha256 across branches.

    No model can help here and none is asked. Two branches read different bytes
    of the same file; whatever they concluded, they did not both conclude it
    about the same world.
    """
    by_relpath: dict[str, dict[str, list[str]]] = {}
    for branch in branches:
        for relpath, sha in branch.sha_by_relpath().items():
            by_relpath.setdefault(relpath, {}).setdefault(sha, []).append(branch.locus_id)

    conflicts: list[dict[str, Any]] = []
    for relpath, by_sha in sorted(by_relpath.items()):
        if len(by_sha) < 2:
            continue
        conflicts.append(
            {
                "relpath": relpath,
                "shas": {sha: sorted(ids) for sha, ids in sorted(by_sha.items())},
                "statement": (
                    f"branches read different bytes of {relpath!r}: "
                    + "; ".join(
                        f"{sha[:12]} in {sorted(ids)}" for sha, ids in sorted(by_sha.items())
                    )
                ),
            }
        )
    return conflicts


def _scan_branch(branch: Branch, pattern: str) -> list[dict[str, Any]] | None:
    """Scan a branch's projected window. `None` if its bytes were not projected."""
    if branch.window_dir is None:
        return None
    hits = ground_mod.scan_window(branch.window_dir, pattern, manifest=branch.manifest)
    return [hit.as_dict() for hit in hits]


def absence_unions(branches: Sequence[Branch]) -> list[dict[str, Any]]:
    """`absence(x, W_A) and absence(x, W_B) |- absence(x, W_A u W_B)`. Nothing wider.

    The union is computed from member window relpaths, so it cannot exceed
    them by construction. A branch whose window contains a hit is not a member,
    and its presence falsifies any claim that reached past the union -- which
    is precisely the case the design exists to catch: every branch truthfully
    asserting absence within its own window, and the file that would refute
    them projected to none of them, or to exactly one.
    """
    patterns: dict[str, list[str]] = {}
    for branch in branches:
        for claim in branch.claims("absence"):
            if claim.pattern is None:
                continue
            patterns.setdefault(claim.pattern, []).append(branch.locus_id)

    unions: list[dict[str, Any]] = []
    for pattern, asserted_by in sorted(patterns.items()):
        members: list[str] = []
        falsifiers: list[dict[str, Any]] = []
        unverified: list[str] = []
        covered: set[str] = set()

        for branch in branches:
            hits = _scan_branch(branch, pattern)
            if hits is None:
                unverified.append(branch.locus_id)
                continue
            if hits:
                falsifiers.append({"locus_id": branch.locus_id, "hits": hits})
            else:
                members.append(branch.locus_id)
                covered.update(branch.relpaths)

        # The union of the member windows. Never the repository, never the
        # union of all windows -- only the ones that were actually scanned
        # clean.
        scope = sorted(covered)
        unions.append(
            {
                "pattern": pattern,
                "asserted_by": sorted(asserted_by),
                "member_loci": sorted(members),
                "scope_relpaths": scope,
                "falsified_by": falsifiers,
                "unverified_loci": sorted(unverified),
                "status": "falsified" if falsifiers else ("pass" if members else "nonbinding"),
                "statement": (
                    f"absence of /{pattern}/ holds over the union of "
                    f"{sorted(members)} = {scope}"
                    + (
                        f", and is falsified beyond that union by "
                        f"{[f['locus_id'] for f in falsifiers]}"
                        if falsifiers
                        else ", and over nothing wider"
                    )
                ),
            }
        )
    return unions


def patternless_absences(branches: Sequence[Branch]) -> list[dict[str, Any]]:
    """Absence claims carrying no regex. Admitted, non-binding, never upgraded."""
    records = []
    for branch in branches:
        for claim in branch.claims("absence"):
            if claim.pattern is None:
                records.append(
                    {
                        "locus_id": branch.locus_id,
                        "kind": "absence",
                        "statement": claim.statement,
                        "reason": (
                            "no predicate.pattern; nothing could falsify it, "
                            "so it is not a verdict"
                        ),
                    }
                )
    return records


def nonmechanizable(branches: Sequence[Branch]) -> list[dict[str, Any]]:
    """Judgment that no check settles. Composition never upgrades it.

    Three branches saying the same non-mechanizable thing is three judgments,
    not evidence. Counting them would be exactly the averaging this fold exists
    to refuse.
    """
    records = []
    for branch in branches:
        if isinstance(branch.outcome, CannotMechanize):
            records.append(
                {
                    "locus_id": branch.locus_id,
                    "kind": "CannotMechanize",
                    "statement": branch.outcome.statement,
                    "reason": "not reducible to a check; permanently non-binding",
                }
            )
        for claim in branch.claims("nonmechanizable"):
            records.append(
                {
                    "locus_id": branch.locus_id,
                    "kind": "nonmechanizable",
                    "statement": claim.statement,
                    "reason": "not reducible to a check; permanently non-binding",
                }
            )
    return records


def open_questions(branches: Sequence[Branch]) -> list[dict[str, Any]]:
    """Branch outcomes that are neither answers nor mechanically settled."""
    records = []
    for branch in branches:
        outcome = branch.outcome
        if isinstance(outcome, InsufficientWindow):
            records.append(
                {
                    "locus_id": branch.locus_id,
                    "kind": "InsufficientWindow",
                    "requested": list(outcome.requested),
                    "reason": outcome.reason,
                }
            )
        elif isinstance(outcome, Contradiction):
            records.append(
                {
                    "locus_id": branch.locus_id,
                    "kind": "Contradiction",
                    "statement": outcome.statement,
                    "source_ids": list(outcome.source_ids),
                }
            )
        elif isinstance(outcome, Ambiguity):
            records.append(
                {
                    "locus_id": branch.locus_id,
                    "kind": "Ambiguity",
                    "readings": list(outcome.readings),
                }
            )
        elif isinstance(outcome, PredicateProposal):
            records.append(
                {
                    "locus_id": branch.locus_id,
                    "kind": "PredicateProposal",
                    "predicate": dict(outcome.predicate),
                    "rationale": outcome.rationale,
                }
            )
    return records


# --------------------------------------------------------------------------
# The fold itself
# --------------------------------------------------------------------------


def mechanical_fold(branches: Sequence[Branch], state: State) -> FoldResidue:
    """Run every mechanical check and update the state. Admits nothing.

    The only state operations here are `mark_stale` and `invalidate`. Branch
    claims were admitted when their branch closed; re-admitting them at the
    fold turns one finding into two and inflates whatever counts them. This
    function has no call to `state.admit` and must not grow one.
    """
    conflicts = divergent_evidence(branches)
    staled: list[str] = []

    for conflict in conflicts:
        # Detection is not propagation. Finding the divergence and leaving the
        # dependent claims binding is the exact defect the worked example
        # originally exposed.
        dependencies: list[str] = []
        for branch in branches:
            source_id = branch.source_id_for(conflict["relpath"])
            if source_id is not None:
                dependencies.extend(qualify(branch.locus_id, [source_id]))
        staled.extend(
            state.mark_stale(
                dependencies,
                reason=(
                    f"divergent evidence at fold: {conflict['statement']}"
                ),
            )
        )

    unions = absence_unions(branches)
    invalidated: list[str] = []
    for union in unions:
        falsifier_loci = {record["locus_id"] for record in union["falsified_by"]}
        # A branch that asserted absence and whose *own* window scans dirty at
        # the fold is invalidated. Its grounding at branch close should already
        # have caught this; when it did not, the window it was grounded against
        # is not the window projected here, and the claim rests on nothing.
        #
        # Note what does not happen: a branch that is merely outside the union
        # is left alone. `L_auth` truthfully asserting absence over `W_auth`
        # stays true when `L_billing` finds a hit in `W_billing` -- what is
        # false is the wider claim nobody was entitled to make.
        for entry in state.entries():
            # `stale` as well as `binding`: an entry the divergence check just
            # staled is one we are being asked to re-check, and re-checking is
            # exactly what happened -- it came back false. Knowing a claim is
            # false outranks knowing it needs a look, and `State.entries`
            # resolves the two overrides in that order.
            if entry.kind != "absence" or entry.status not in (BINDING, STALE):
                continue
            if entry.locus_id in union["asserted_by"] and entry.locus_id in falsifier_loci:
                state.invalidate(
                    entry.entry_id,
                    reason=(
                        f"absence of /{union['pattern']}/ falsified at fold: the branch's own "
                        "projected window contains a match"
                    ),
                )
                invalidated.append(entry.entry_id)

    return FoldResidue(
        contradictions=tuple(conflicts),
        absence_unions=tuple(unions),
        nonbinding=tuple(patternless_absences(branches) + nonmechanizable(branches)),
        open_questions=tuple(open_questions(branches)),
        staled_entries=tuple(dict.fromkeys(staled)),
        invalidated_entries=tuple(dict.fromkeys(invalidated)),
        branch_windows=tuple(
            {
                "locus_id": branch.locus_id,
                "window_id": branch.window_id,
                "relpaths": list(branch.relpaths),
            }
            for branch in branches
        ),
    )


def parse_fold_outcome(raw: str | bytes | Mapping[str, Any]) -> Outcome:
    """Parse a fold's return. `Answer` is refused.

    Not because an answer would be wrong, but because the fold is the one place
    where being able to answer is a liability: the residue it was handed is
    exactly the material a model will smooth over if allowed to.
    """
    outcome = parse_outcome(raw)
    kind = kind_of(outcome)
    if kind not in FOLD_ADMISSIBLE_KINDS:
        raise Inadmissible(
            f"{kind} is not admissible at a fold; expected one of "
            f"{FOLD_ADMISSIBLE_KINDS}. A fold discriminates, it does not reconcile."
        )
    return outcome
