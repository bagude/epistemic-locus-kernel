"""Shared epistemic state: a fold of an append-only log.

Nothing here mutates. An entry is admitted once; afterwards it is retracted,
staled or invalidated by *appending* an event, and the current status is
recomputed by folding the whole log. Withdrawing a claim therefore leaves the
reason it was ever held intact, which is the only way an audit can ask why.

`binding()` is the narrow gate: claims a machine verified, that nothing has
since withdrawn, staled or invalidated.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from kernel.evidence import EvidenceLog
from kernel.ground import ERROR, FAIL, NONBINDING, PASS, GroundedClaim

BINDING = "binding"
REFUTED = "refuted"
UNGROUNDED = "ungrounded"
NON_BINDING = "nonbinding"
RETRACTED = "retracted"
STALE = "stale"
INVALID = "invalid"

_FROM_VERDICT = {
    PASS: BINDING,
    FAIL: REFUTED,
    ERROR: UNGROUNDED,
    NONBINDING: NON_BINDING,
}


def qualify(locus_id: str, source_ids: Iterable[str]) -> tuple[str, ...]:
    """Namespace source ids by the locus whose window defined them.

    `S1` means nothing globally: it is the first source of *some* window, and
    two branches given different files both call theirs `S1`. Dependencies are
    stored as `<locus_id>:<source_id>` so a fold can stale exactly the entries
    that rest on the file that drifted, in the branch that saw it.
    """
    return tuple(
        sid if ":" in sid else f"{locus_id}:{sid}" for sid in source_ids
    )


@dataclass(frozen=True)
class Entry:
    entry_id: str
    locus_id: str
    kind: str
    statement: str
    verdict_status: str
    dependencies: tuple[str, ...]
    window_id: str | None
    status: str
    history: tuple[Mapping[str, Any], ...] = field(default=())

    def as_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "locus_id": self.locus_id,
            "kind": self.kind,
            "statement": self.statement,
            "verdict": self.verdict_status,
            "dependencies": list(self.dependencies),
            "window_id": self.window_id,
            "status": self.status,
            "history": [dict(event) for event in self.history],
        }


class State:
    """An append-only claim log plus the fold that reads it."""

    def __init__(
        self,
        log_path: str | os.PathLike[str],
        *,
        sandbox_root: str | os.PathLike[str] | None = None,
    ) -> None:
        self.log = EvidenceLog(log_path, sandbox_root=sandbox_root)

    # -- appending -------------------------------------------------------

    def admit(
        self,
        locus_id: str,
        grounded: GroundedClaim,
        *,
        window_id: str | None = None,
        index: int = 0,
    ) -> str:
        """Admit one grounded claim. Verdict comes from the machine, not the caller.

        Callers admit when a branch *closes*. A fold must never call this for a
        branch claim -- it was already admitted here, and re-admission is how
        one branch's finding silently becomes two independent findings.
        """
        entry_id = f"{locus_id}#{index}"
        self.log.append(
            "admit",
            entry_id=entry_id,
            locus_id=locus_id,
            claim_kind=grounded.claim.kind,
            statement=grounded.statement or grounded.claim.statement,
            verdict=grounded.verdict.status,
            verdict_detail=grounded.verdict.detail,
            dependencies=list(qualify(locus_id, grounded.dependencies)),
            window_id=window_id,
            scope=dict(grounded.scope) if grounded.scope else None,
        )
        return entry_id

    def retract(self, entry_id: str, reason: str) -> None:
        self.log.append("retract", entry_id=entry_id, reason=reason)

    def invalidate(self, entry_id: str, reason: str) -> None:
        self.log.append("invalidate", entry_id=entry_id, reason=reason)

    def mark_stale_entries(self, entry_ids: Iterable[str], reason: str) -> list[str]:
        marked = []
        for entry_id in entry_ids:
            self.log.append("stale", entry_id=entry_id, reason=reason)
            marked.append(entry_id)
        return marked

    def mark_stale(self, source_ids: Sequence[str], reason: str) -> list[str]:
        """Stale every entry that depends on any of `source_ids`.

        Detection is not propagation. Finding that a source drifted and *not*
        calling this is the defect the pii_audit example originally exposed:
        the divergence was in the log and the dependent claims went on counting
        as binding.
        """
        wanted = set(source_ids)
        affected = [
            entry.entry_id
            for entry in self.entries()
            if wanted.intersection(entry.dependencies) and entry.status not in (RETRACTED, STALE)
        ]
        return self.mark_stale_entries(affected, reason)

    # -- folding ---------------------------------------------------------

    def entries(self) -> list[Entry]:
        """Fold the log into current entries. Pure; reads, never writes."""
        admitted: dict[str, dict[str, Any]] = {}
        order: list[str] = []

        for record in self.log:
            payload = record.payload
            entry_id = payload.get("entry_id")
            if entry_id is None:
                continue

            if record.kind == "admit":
                if entry_id in admitted:
                    # Idempotent by construction: admitting the same entry id
                    # twice records the event but never doubles the claim.
                    admitted[entry_id]["history"].append({"event": "duplicate_admit"})
                    continue
                admitted[entry_id] = {
                    "locus_id": payload.get("locus_id", ""),
                    "kind": payload.get("claim_kind", ""),
                    "statement": payload.get("statement", ""),
                    "verdict": payload.get("verdict", ERROR),
                    "dependencies": tuple(payload.get("dependencies", ())),
                    "window_id": payload.get("window_id"),
                    "overrides": [],
                    "history": [{"event": "admit", "verdict": payload.get("verdict")}],
                }
                order.append(entry_id)
                continue

            if entry_id not in admitted:
                continue
            if record.kind in ("retract", "stale", "invalidate"):
                admitted[entry_id]["overrides"].append(record.kind)
                admitted[entry_id]["history"].append(
                    {"event": record.kind, "reason": payload.get("reason", "")}
                )

        results: list[Entry] = []
        for entry_id in order:
            data = admitted[entry_id]
            status = _FROM_VERDICT.get(data["verdict"], UNGROUNDED)
            overrides = data["overrides"]
            # Retraction is the model/harness withdrawing a claim outright and
            # outranks staleness, which only says "re-check me".
            if "retract" in overrides:
                status = RETRACTED
            elif "invalidate" in overrides:
                status = INVALID
            elif "stale" in overrides:
                status = STALE
            results.append(
                Entry(
                    entry_id=entry_id,
                    locus_id=data["locus_id"],
                    kind=data["kind"],
                    statement=data["statement"],
                    verdict_status=data["verdict"],
                    dependencies=data["dependencies"],
                    window_id=data["window_id"],
                    status=status,
                    history=tuple(data["history"]),
                )
            )
        return results

    def binding(self) -> list[Entry]:
        """Claims currently doing work.

        A stale entry is not here and is not gone either. Nothing in this
        kernel decides *when* a stale entry gets re-verified; the state knows
        which claims need re-checking and will not act on it. That is the next
        scheduler policy, and it is a policy question.
        """
        return [entry for entry in self.entries() if entry.status == BINDING]

    def stale(self) -> list[Entry]:
        return [entry for entry in self.entries() if entry.status == STALE]

    def by_id(self, entry_id: str) -> Entry | None:
        for entry in self.entries():
            if entry.entry_id == entry_id:
                return entry
        return None

    def dependents_of(self, source_ids: Sequence[str]) -> list[Entry]:
        wanted = set(source_ids)
        return [entry for entry in self.entries() if wanted.intersection(entry.dependencies)]
