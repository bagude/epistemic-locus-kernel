"""Append-only evidence log.

Every decision the harness makes -- a projection, a grounding verdict, a read
denial, a scheduler refusal -- lands here as one JSON line. The log is the
audit trail, so the actor being audited must not be able to reach it.

`assert_actor_cannot_write` is the mechanism: the evidence root is asserted to
resolve *outside* the sandbox the locus runs in. Combined with the locus class
owning no write tool at all, the trail is unreachable twice over. Only the
first of those survives adding a write channel, which is why adding one is a
rebuild rather than an extension.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from kernel.paths import contains, resolve
from kernel.window import digest_bytes

GENESIS = "0" * 64


class EvidenceError(Exception):
    """The evidence trail is not in a state that can be trusted."""


def assert_actor_cannot_write(
    evidence_root: str | os.PathLike[str],
    sandbox_root: str | os.PathLike[str],
) -> Path:
    """Raise unless the evidence root resolves outside the actor's sandbox.

    Resolves both sides first: an evidence directory reached through a symlink
    that lands inside the sandbox is inside the sandbox.
    """
    resolved_evidence = resolve(evidence_root)
    resolved_sandbox = resolve(sandbox_root)
    if contains(resolved_sandbox, resolved_evidence):
        raise EvidenceError(
            f"evidence root {resolved_evidence} is inside the actor sandbox "
            f"{resolved_sandbox}; the audit trail would be within reach of the audited"
        )
    return resolved_evidence


@dataclass(frozen=True)
class Record:
    seq: int
    kind: str
    prev: str
    digest: str
    payload: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "kind": self.kind,
            "prev": self.prev,
            "digest": self.digest,
            "payload": dict(self.payload),
        }


def _canonical(node: Any) -> str:
    return json.dumps(node, sort_keys=True, separators=(",", ":"))


class EvidenceLog:
    """A JSONL file opened for append and never for truncation.

    Each record carries the digest of the one before it. Append-only is a
    discipline; the chain is what makes a violation of it *detectable* -- an
    edited or excised line breaks every digest after it.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        sandbox_root: str | os.PathLike[str] | None = None,
    ) -> None:
        self.path = Path(os.path.abspath(os.fspath(path)))
        if sandbox_root is not None:
            assert_actor_cannot_write(self.path.parent, sandbox_root)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # -- writing ---------------------------------------------------------

    # `kind` is positional-only so a payload may itself carry a "kind" field --
    # outcome records do, and losing them to a signature collision would be a
    # silent hole in the trail.
    def append(self, kind: str, /, **payload: Any) -> Record:
        previous = self.last()
        prev_digest = previous.digest if previous else GENESIS
        seq = (previous.seq + 1) if previous else 0
        body = {"seq": seq, "kind": kind, "prev": prev_digest, "payload": payload}
        digest = digest_bytes(_canonical(body).encode("utf-8"))
        record = Record(seq=seq, kind=kind, prev=prev_digest, digest=digest, payload=payload)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(_canonical(record.as_dict()) + "\n")
        return record

    # -- reading ---------------------------------------------------------

    def __iter__(self) -> Iterator[Record]:
        if not self.path.is_file():
            return
        with open(self.path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    document = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise EvidenceError(f"{self.path}:{line_number} is not JSON: {exc}") from exc
                yield Record(
                    seq=document["seq"],
                    kind=document["kind"],
                    prev=document["prev"],
                    digest=document["digest"],
                    payload=document.get("payload", {}),
                )

    def records(self) -> list[Record]:
        return list(self)

    def last(self) -> Record | None:
        found: Record | None = None
        for record in self:
            found = record
        return found

    def of_kind(self, kind: str) -> list[Record]:
        return [record for record in self if record.kind == kind]

    # -- integrity -------------------------------------------------------

    def verify_chain(self) -> None:
        """Raise `EvidenceError` on the first record that does not follow.

        Catches truncation, insertion, reordering and in-place edits. Does not
        catch wholesale replacement of the file by a well-formed forgery -- for
        that the log would have to be signed or held by another party, and this
        kernel claims neither.
        """
        expected_prev = GENESIS
        expected_seq = 0
        for record in self:
            if record.seq != expected_seq:
                raise EvidenceError(f"seq {record.seq} where {expected_seq} was expected")
            if record.prev != expected_prev:
                raise EvidenceError(
                    f"record {record.seq} chains to {record.prev[:12]}, "
                    f"expected {expected_prev[:12]}"
                )
            body = {
                "seq": record.seq,
                "kind": record.kind,
                "prev": record.prev,
                "payload": dict(record.payload),
            }
            recomputed = digest_bytes(_canonical(body).encode("utf-8"))
            if recomputed != record.digest:
                raise EvidenceError(f"record {record.seq} digest does not match its content")
            expected_prev = record.digest
            expected_seq += 1
