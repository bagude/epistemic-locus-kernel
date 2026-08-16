"""Outcome sum type, claim types, and the result parser.

The parser is a boundary. Model text enters as bytes and leaves as exactly one
of six frozen values, or it does not leave at all. There is no partial outcome,
no soft answer, and no confidence.

All six outcome kinds close a locus successfully. `InsufficientWindow` is a
peer of `Answer`, not a failure of it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

# --------------------------------------------------------------------------
# The confidence rejection
# --------------------------------------------------------------------------

# Rejected as *field names*, recursively, at any depth of a result body. This
# is structural: the outcome types have no slot for self-reported confidence,
# and the parser refuses to accept a body that tries to invent one. Prose in a
# value is deliberately not policed -- policing prose is not a mechanism, and a
# hedge in prose is not a slot. A hedged answer is a different outcome kind.
_CONFIDENCE_FIELD = re.compile(r"confidence|certainty|score|probability", re.I)


class ParseError(Exception):
    """A result body could not be read as exactly one outcome.

    Never caught into a degraded Answer. `run_locus` turns this into an
    Escalation; see `kernel.scheduler`.
    """


class ConfidenceRejected(ParseError):
    """The body carried a self-reported confidence field."""


# --------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------

CLAIM_KINDS = ("cited", "predicate", "absence", "nonmechanizable")


@dataclass(frozen=True)
class Claim:
    """One assertion inside an Answer.

    `kind` decides how the harness grounds it, not how strongly the model
    believes it:

    cited            names source_ids from window.json; harness re-hashes
    predicate        a machine-evaluable spec; harness runs it, verdict wins
    absence          must carry predicate.pattern; harness scans whole window
    nonmechanizable  judgment; admitted permanently non-binding
    """

    kind: str
    statement: str
    source_ids: tuple[str, ...] = ()
    predicate: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.kind not in CLAIM_KINDS:
            raise ParseError(f"unknown claim kind: {self.kind!r}")
        if not self.statement:
            raise ParseError("claim has no statement")

    @property
    def pattern(self) -> str | None:
        if not self.predicate:
            return None
        got = self.predicate.get("pattern")
        return got if isinstance(got, str) and got else None


# --------------------------------------------------------------------------
# Outcomes -- the sum type
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Answer:
    """The window supports the claims being made.

    Note what is absent: there is no confidence field, and adding one is not an
    ergonomics improvement. A claim you would want to hedge is one of the other
    five kinds.
    """

    claims: tuple[Claim, ...]


@dataclass(frozen=True)
class InsufficientWindow:
    """A source was needed that was not projected.

    Costs the locus nothing. Whether `requested` is affordable is decided by
    fixed policy at the scheduler, never by how persuasively it was asked for.
    """

    requested: tuple[str, ...]
    reason: str = ""


@dataclass(frozen=True)
class Contradiction:
    """Two things in the window cannot both hold."""

    statement: str
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PredicateProposal:
    """A machine-evaluable test that would settle the question."""

    predicate: Mapping[str, Any]
    rationale: str = ""


@dataclass(frozen=True)
class Ambiguity:
    """The task admits readings the window cannot separate."""

    readings: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class CannotMechanize:
    """The claim is real but not reducible to a check."""

    statement: str
    rationale: str = ""


Outcome = (
    Answer
    | InsufficientWindow
    | Contradiction
    | PredicateProposal
    | Ambiguity
    | CannotMechanize
)

OUTCOME_KINDS = (
    "Answer",
    "InsufficientWindow",
    "Contradiction",
    "PredicateProposal",
    "Ambiguity",
    "CannotMechanize",
)


def closes_successfully(outcome: Any) -> bool:
    """Every outcome kind closes a locus successfully.

    Not-knowing is a peer of knowing. This function returning True for
    `InsufficientWindow` is the whole point -- a locus that could not see
    enough did its job by saying so.
    """
    return isinstance(
        outcome,
        (
            Answer,
            InsufficientWindow,
            Contradiction,
            PredicateProposal,
            Ambiguity,
            CannotMechanize,
        ),
    )


def kind_of(outcome: Any) -> str:
    if not closes_successfully(outcome):
        raise ParseError(f"not an outcome: {type(outcome).__name__}")
    return type(outcome).__name__


# --------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------


def _reject_confidence(node: Any, path: str = "body") -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if isinstance(key, str) and _CONFIDENCE_FIELD.search(key):
                raise ConfidenceRejected(
                    f"self-reported confidence field {path}.{key!r}; "
                    "a hedged answer is a different outcome kind, not a weaker one"
                )
            _reject_confidence(value, f"{path}.{key}")
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            _reject_confidence(value, f"{path}[{index}]")


def _strings(body: Mapping[str, Any], key: str, required: bool = True) -> tuple[str, ...]:
    got = body.get(key, ())
    if got in (None, ()):
        if required:
            raise ParseError(f"{key} is required and must be a non-empty list")
        return ()
    if isinstance(got, str) or not isinstance(got, (list, tuple)):
        raise ParseError(f"{key} must be a list of strings, got {type(got).__name__}")
    for item in got:
        if not isinstance(item, str):
            raise ParseError(f"{key} must contain only strings")
    if required and not got:
        raise ParseError(f"{key} must be non-empty")
    return tuple(got)


def _parse_claim(raw: Any) -> Claim:
    if not isinstance(raw, Mapping):
        raise ParseError("each claim must be an object")
    kind = raw.get("kind")
    if not isinstance(kind, str):
        raise ParseError("claim.kind must be a string")
    statement = raw.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        raise ParseError("claim.statement must be a non-empty string")
    predicate = raw.get("predicate")
    if predicate is not None and not isinstance(predicate, Mapping):
        raise ParseError("claim.predicate must be an object")
    return Claim(
        kind=kind,
        statement=statement,
        source_ids=_strings(raw, "source_ids", required=False),
        predicate=dict(predicate) if predicate is not None else None,
    )


def parse_outcome(raw: str | bytes | Mapping[str, Any]) -> Outcome:
    """Read a result body into exactly one outcome, or raise.

    Raising is the point. A malformed result escalates to a human; it never
    degrades into a partial Answer.
    """
    if isinstance(raw, (str, bytes)):
        try:
            document = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ParseError(f"result is not JSON: {exc}") from exc
    else:
        document = raw

    if not isinstance(document, Mapping):
        raise ParseError("result must be a JSON object")

    kind = document.get("kind")
    if not isinstance(kind, str):
        raise ParseError("result.kind must be a string")
    if kind not in OUTCOME_KINDS:
        raise ParseError(f"unknown outcome kind: {kind!r}; expected one of {OUTCOME_KINDS}")

    body = document.get("body", {})
    if not isinstance(body, Mapping):
        raise ParseError("result.body must be an object")

    # Before anything else. A body that self-reports confidence is refused
    # whatever else it got right.
    _reject_confidence(body)
    _reject_confidence({k: v for k, v in document.items() if k != "body"}, "result")

    if kind == "Answer":
        raw_claims = body.get("claims")
        if not isinstance(raw_claims, (list, tuple)) or not raw_claims:
            raise ParseError("Answer.body.claims must be a non-empty list")
        return Answer(claims=tuple(_parse_claim(c) for c in raw_claims))

    if kind == "InsufficientWindow":
        return InsufficientWindow(
            requested=_strings(body, "requested"),
            reason=str(body.get("reason", "")),
        )

    if kind == "Contradiction":
        statement = body.get("statement")
        if not isinstance(statement, str) or not statement.strip():
            raise ParseError("Contradiction.body.statement must be a non-empty string")
        return Contradiction(
            statement=statement,
            source_ids=_strings(body, "source_ids", required=False),
        )

    if kind == "PredicateProposal":
        predicate = body.get("predicate")
        if not isinstance(predicate, Mapping) or not predicate:
            raise ParseError("PredicateProposal.body.predicate must be a non-empty object")
        return PredicateProposal(
            predicate=dict(predicate),
            rationale=str(body.get("rationale", "")),
        )

    if kind == "Ambiguity":
        readings = _strings(body, "readings")
        if len(readings) < 2:
            raise ParseError("Ambiguity.body.readings must name at least two readings")
        return Ambiguity(readings=readings, note=str(body.get("note", "")))

    statement = body.get("statement")
    if not isinstance(statement, str) or not statement.strip():
        raise ParseError("CannotMechanize.body.statement must be a non-empty string")
    return CannotMechanize(
        statement=statement,
        rationale=str(body.get("rationale", "")),
    )
