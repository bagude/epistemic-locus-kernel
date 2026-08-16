"""The scheduler. Fixed policy, no model.

Selection is a verdict. Declining to expand a branch is the conclusion that the
expansion was unnecessary, and it is reached by arithmetic over a frozen
`Policy` -- numbers and path prefixes -- not by weighing how persuasively a
locus asked. Every decision is logged.

Two things reach a human rather than being absorbed:

* `Unanswerable` -- the inquiry needed evidence policy would not buy.
* `Escalation` -- something happened that no outcome kind describes: a result
  that would not parse, or a locus probing the boundary repeatedly.

Neither is a failure of the locus that produced it. `InsufficientWindow` costs
a locus nothing; it propagates here and becomes `Unanswerable` if the budget is
spent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from kernel.locus import Executor, LocusResult, LocusSpec, Runtime, run_locus
from kernel.state import State
from kernel.types import InsufficientWindow, Outcome, kind_of


@dataclass(frozen=True)
class Policy:
    """Frozen numbers and prefixes. Nothing here is inferred at runtime."""

    max_expansions: int = 2
    max_denials_per_locus: int = 3
    max_window_sources: int = 24
    #: Root-relative prefixes an expansion may reach. Empty means "anywhere
    #: under the source root", which is still not "anywhere".
    expansion_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Unanswerable:
    """A deliverable, not an error. The inquiry ends and a human sees why."""

    question: str
    requested: tuple[str, ...]
    reason: str
    expansions_used: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "Unanswerable",
            "question": self.question,
            "requested": list(self.requested),
            "reason": self.reason,
            "expansions_used": self.expansions_used,
        }


@dataclass(frozen=True)
class Escalation:
    """A deliverable. Something no outcome kind describes."""

    kind: str
    detail: str
    locus_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": "Escalation",
            "escalation_kind": self.kind,
            "detail": self.detail,
            "locus_id": self.locus_id,
        }


@dataclass(frozen=True)
class ExpansionDecision:
    granted: bool
    reason: str
    granted_paths: tuple[str, ...] = ()
    refused_paths: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "granted": self.granted,
            "reason": self.reason,
            "granted_paths": list(self.granted_paths),
            "refused_paths": list(self.refused_paths),
        }


@dataclass(frozen=True)
class Resolution:
    """What the inquiry produced, plus every locus that contributed."""

    result: Outcome | Unanswerable | Escalation
    loci: tuple[LocusResult, ...] = ()

    @property
    def kind(self) -> str:
        if isinstance(self.result, (Unanswerable, Escalation)):
            return type(self.result).__name__
        return kind_of(self.result)


def decide_expansion(
    policy: Policy,
    requested: Sequence[str],
    current: Sequence[str],
    expansions_used: int,
    *,
    source_root: str | os.PathLike[str] | None = None,
) -> ExpansionDecision:
    """Pure policy arithmetic. No model, no I/O beyond an existence check.

    Written as a free function so it can be exercised without a scheduler, a
    runtime, or an executor: a policy you cannot evaluate in isolation is a
    policy nobody can audit.
    """
    if expansions_used >= policy.max_expansions:
        return ExpansionDecision(
            granted=False,
            reason=(
                f"expansion budget spent ({expansions_used}/{policy.max_expansions}); "
                "the window is what policy will buy for this inquiry"
            ),
            refused_paths=tuple(requested),
        )

    already = set(current)
    granted: list[str] = []
    refused: list[str] = []

    for path in requested:
        if path in already:
            refused.append(path)
            continue
        if os.path.isabs(path) or ".." in Path(path).parts:
            refused.append(path)
            continue
        if policy.expansion_prefixes and not any(
            path == prefix or path.startswith(prefix.rstrip("/") + "/")
            for prefix in policy.expansion_prefixes
        ):
            refused.append(path)
            continue
        if source_root is not None and not (Path(source_root) / path).is_file():
            refused.append(path)
            continue
        granted.append(path)

    if not granted:
        return ExpansionDecision(
            granted=False,
            reason="no requested path is both new and within the expansion prefixes",
            refused_paths=tuple(refused),
        )

    if len(already) + len(granted) > policy.max_window_sources:
        return ExpansionDecision(
            granted=False,
            reason=(
                f"expansion would take the window to {len(already) + len(granted)} sources, "
                f"over the ceiling of {policy.max_window_sources}"
            ),
            refused_paths=tuple(requested),
        )

    return ExpansionDecision(
        granted=True,
        reason=f"granted {len(granted)} of {len(requested)} requested source(s)",
        granted_paths=tuple(granted),
        refused_paths=tuple(refused),
    )


class Scheduler:
    """Runs loci under a fixed policy. Holds no beliefs."""

    def __init__(self, runtime: Runtime, state: State, policy: Policy | None = None) -> None:
        self.runtime = runtime
        self.state = state
        self.policy = policy or Policy()

    def pursue(
        self,
        spec: LocusSpec,
        executor: Executor,
    ) -> Resolution:
        evidence = self.runtime.evidence_log()
        loci: list[LocusResult] = []
        current = spec
        expansions_used = 0

        while True:
            result = run_locus(
                self.runtime,
                current,
                executor,
                self.state,
                denial_limit=self.policy.max_denials_per_locus,
            )
            loci.append(result)

            # Boundary probing terminates before anything the locus said is
            # considered. A permitted region that can be searched by repeated
            # near-miss reads is not a boundary.
            if result.denials > self.policy.max_denials_per_locus:
                escalation = Escalation(
                    kind="denial_pattern",
                    detail=(
                        f"{result.denials} read denials exceeds "
                        f"max_denials_per_locus={self.policy.max_denials_per_locus}"
                    ),
                    locus_id=result.locus_id,
                )
                evidence.append("escalation", **escalation.as_dict())
                return Resolution(result=escalation, loci=tuple(loci))

            if result.parse_error is not None:
                escalation = Escalation(
                    kind="parse_failure",
                    detail=result.parse_error,
                    locus_id=result.locus_id,
                )
                evidence.append("escalation", **escalation.as_dict())
                return Resolution(result=escalation, loci=tuple(loci))

            outcome = result.outcome
            if not isinstance(outcome, InsufficientWindow):
                return Resolution(result=outcome, loci=tuple(loci))

            decision = decide_expansion(
                self.policy,
                outcome.requested,
                current.relpaths,
                expansions_used,
                source_root=current.source_root,
            )
            # Selection is a verdict, so it is logged like one.
            evidence.append(
                "expansion_decision",
                locus_id=result.locus_id,
                requested=list(outcome.requested),
                **decision.as_dict(),
            )

            if not decision.granted:
                unanswerable = Unanswerable(
                    question=current.task,
                    requested=tuple(outcome.requested),
                    reason=decision.reason,
                    expansions_used=expansions_used,
                )
                evidence.append("unanswerable", **unanswerable.as_dict())
                return Resolution(result=unanswerable, loci=tuple(loci))

            expansions_used += 1
            # A *new* locus, with a wider window. The locus that said
            # "InsufficientWindow" closed successfully and is not re-run, not
            # penalised, and not asked to try harder.
            current = replace(
                current,
                locus_id=f"{spec.locus_id}+{expansions_used}",
                relpaths=tuple(sorted(set(current.relpaths) | set(decision.granted_paths))),
            )
