#!/usr/bin/env python3
"""Worked example, offline and deterministic.

    Question: does any code path write a customer e-mail to the log
              without redaction?

Four files, three branches, three different windows, one source edit between
two spawns, and a fold. The model is a `ScriptedExecutor`, so every line below
is reproducible and nothing here depends on a model behaving well -- which is
the point. The failure this design catches is not a model lying. It is a model
telling the truth about a window that is not the world.

    python3 examples/pii_audit/run.py

What the run shows:

1. `L_auth` and `L_common` both truthfully assert absence within their own
   windows. Neither was given `billing/invoice.py`. Neither can tell.
2. The union of their windows is still not the repository, and it is falsified
   by the one window that does contain the hit.
3. A source edit between two spawns is caught from the manifests alone -- no
   model -- and `L_auth`'s two grounded claims drop out of `binding()`.
4. The fold returns a discriminating question, not a summary.
5. An `Answer` submitted at the fold is refused.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel import fold as fold_mod  # noqa: E402
from kernel import window as window_mod  # noqa: E402
from kernel.locus import LocusSpec, Runtime, ScriptedExecutor, run_locus  # noqa: E402
from kernel.state import State  # noqa: E402

QUESTION = "does any code path write a customer e-mail to the log without redaction?"
# An address reaching a log call with no redact() between the call and the
# attribute. Matches `log.info(f"... {user.email}")` and not
# `log.info("...", redact(user.email))`. It is a crude predicate and it is
# meant to be: the harness runs it and reports what it found, so a bad regex
# produces a visibly wrong verdict rather than a confident summary.
UNREDACTED = r"log\.\w+\((?:(?!redact).)*\.email"

WORLD_BIAS = """\
You are one locus in an audit of a Python service. The repository logs through
a single helper in `common/logging.py`. Customer e-mail addresses are personal
data and must be masked before they reach a log sink."""

CLASS_BIAS = (Path(ROOT) / ".claude" / "agents" / "reader.md").read_text(encoding="utf-8")


def rule(title: str) -> None:
    print(f"\n{title}\n" + "-" * max(len(title), 60))


def branch_results():
    """What each locus returns. Every one of these is honest.

    `L_auth` and `L_common` are not being careless and they are not hedging.
    Each has read its whole window, found no unredacted address in it, and said
    so with a regex the harness can falsify. The claim is true. The window is
    not the world, and from the inside there is no way to notice.
    """
    return {
        "L_auth": {
            "kind": "Answer",
            "body": {
                "claims": [
                    {
                        "kind": "cited",
                        "statement": "login() masks the address through redact() before logging",
                        "source_ids": ["S1", "S2"],
                    },
                    {
                        "kind": "absence",
                        "statement": "no unredacted e-mail reaches a log sink",
                        "predicate": {"pattern": UNREDACTED},
                    },
                ]
            },
        },
        "L_common": {
            "kind": "Answer",
            "body": {
                "claims": [
                    {
                        "kind": "predicate",
                        "statement": "redact() is the only masking helper and it is one function",
                        "predicate": {"name": "match_count_equals", "source_id": "S2",
                                      "pattern": r"^def redact", "value": 1},
                    },
                    {
                        "kind": "absence",
                        "statement": "no unredacted e-mail reaches a log sink",
                        "predicate": {"pattern": UNREDACTED},
                    },
                ]
            },
        },
        "L_billing": {
            "kind": "Answer",
            "body": {
                "claims": [
                    {
                        "kind": "cited",
                        "statement": (
                            "invoice.send() interpolates user.email into a log line with no "
                            "redact() call on the path"
                        ),
                        "source_ids": ["S1"],
                    },
                    {
                        "kind": "nonmechanizable",
                        "statement": (
                            "this module reads as if it predates the redaction convention"
                        ),
                    },
                ]
            },
        },
    }


def main() -> int:
    workspace = tempfile.mkdtemp(prefix="pii_audit_")
    base = Path(workspace)
    source_root = base / "repo"
    shutil.copytree(Path(__file__).resolve().parent / "repo", source_root)

    runtime = Runtime(
        runtime_root=base / "runtime",
        # Outside the runtime root, which is where every sandbox lives. The
        # locus class also holds no write tool, so the trail is out of reach
        # twice over -- but only this one survives adding a write channel.
        evidence_root=base / "evidence",
        world_bias=WORLD_BIAS,
        class_bias=CLASS_BIAS,
    )
    state = State(runtime.evidence_root / "state.jsonl")
    executor = ScriptedExecutor(branch_results())

    def spec(locus_id, relpaths):
        return LocusSpec(
            locus_id=locus_id, task=QUESTION, source_root=source_root, relpaths=tuple(relpaths)
        )

    rule("1. three branches, three windows")
    print(f"question: {QUESTION}\nrepository: {sorted(p.name for p in source_root.rglob('*.py'))}\n")

    auth = run_locus(runtime, spec("L_auth", ["auth/login.py", "common/redact.py"]), executor, state)
    print(f"  L_auth     window {auth.manifest['window_id']}  "
          f"{list(window_mod.relpaths(auth.manifest))}")

    # --- a source edit between two spawns ---------------------------------
    # Someone 'simplifies' redact() while the audit is running. L_auth has
    # already closed against the old bytes. Its window does not change --
    # projection is a copy -- so what changes is the world, not the past.
    (source_root / "common" / "redact.py").write_text(
        '"""The single masking helper."""\n\n\ndef redact(value):\n    return str(value)\n',
        encoding="utf-8",
    )

    common = run_locus(
        runtime, spec("L_common", ["common/logging.py", "common/redact.py"]), executor, state
    )
    print(f"  L_common   window {common.manifest['window_id']}  "
          f"{list(window_mod.relpaths(common.manifest))}")

    billing = run_locus(runtime, spec("L_billing", ["billing/invoice.py"]), executor, state)
    print(f"  L_billing  window {billing.manifest['window_id']}  "
          f"{list(window_mod.relpaths(billing.manifest))}")

    print("\n  every branch closed successfully:")
    for result in (auth, common, billing):
        print(f"    {result.locus_id:<10} {result.kind}")

    rule("2. what each branch got as a machine verdict")
    for result in (auth, common, billing):
        for grounded in result.grounded:
            print(f"  {result.locus_id:<10} {grounded.claim.kind:<16} "
                  f"{grounded.verdict.status:<10} {grounded.verdict.detail[:78]}")

    print(f"\n  binding claims after three branches: {len(state.binding())}")
    print("  note L_auth's absence claim: true of W_auth, and W_auth is not the repository.")

    rule("3. the fold window -- manifests are evidence, not argument")
    fold_sandbox = runtime.runtime_root / "folds" / "F_1" / "sandbox"
    fold_sandbox.mkdir(parents=True, exist_ok=True)
    fold_window = fold_mod.build_fold_window(fold_sandbox, [auth, common, billing])
    branches = fold_mod.collect_branches(fold_window)
    for branch in branches:
        print(f"  {branch.locus_id:<10} {branch.window_id}  {list(branch.relpaths)}")
    print("\n  without window.json the fold cannot see that W_auth != W_common != W_billing,")
    print("  and merges two window-scoped negatives into a repository-wide one.")

    rule("4. the mechanical layer -- runs first, as a program, no model")
    residue = fold_mod.mechanical_fold(branches, state)

    print("  divergent evidence:")
    for conflict in residue.contradictions:
        print(f"    {conflict['statement']}")
    if not residue.contradictions:
        print("    none")

    print("\n  absence union:")
    for union in residue.absence_unions:
        print(f"    pattern     /{union['pattern']}/")
        print(f"    asserted by {union['asserted_by']}")
        print(f"    members     {union['member_loci']}")
        print(f"    scope       {union['scope_relpaths']}")
        print(f"    status      {union['status'].upper()}")
        for falsifier in union["falsified_by"]:
            hit = falsifier["hits"][0]
            print(f"    falsified   {falsifier['locus_id']} -> "
                  f"{hit['relpath']}:{hit['line']}  {hit['text'].strip()}")

    print("\n  admitted permanently non-binding:")
    for record in residue.nonbinding:
        print(f"    {record['locus_id']:<10} {record['statement'][:66]}")
    if not residue.nonbinding:
        print("    none")

    rule("5. detection propagated to the dependents")
    print(f"  staled by the fold: {list(residue.staled_entries)}")
    for entry in state.entries():
        print(f"    {entry.entry_id:<14} {entry.kind:<16} {entry.status}")
    print(f"\n  binding claims after the fold: {len(state.binding())}")
    print("  L_auth read common/redact.py before the edit and L_common read it after.")
    print("  Caught from the two manifests alone -- no model was asked.")

    rule("6. the fold returns a discriminating question, not a summary")
    fold_answer = json.dumps(
        {
            "kind": "Answer",
            "body": {
                "claims": [
                    {
                        "kind": "cited",
                        "statement": "the service does not leak e-mail to the log",
                        "source_ids": ["S1"],
                    }
                ]
            },
        }
    )
    try:
        fold_mod.parse_fold_outcome(fold_answer)
        print("  ERROR: the fold was allowed to answer")
        return 1
    except fold_mod.Inadmissible as exc:
        print(f"  Answer refused: {exc}")

    discriminating = fold_mod.parse_fold_outcome(
        json.dumps(
            {
                "kind": "Contradiction",
                "body": {
                    "statement": (
                        "L_auth and L_common assert absence of unredacted e-mail over windows "
                        "that exclude billing/invoice.py, where line 11 interpolates user.email "
                        "with no redact() on the path; and the two branches read different bytes "
                        "of common/redact.py, so they do not agree on whether redact() masks "
                        "anything. Which revision of redact.py is the deployed one?"
                    ),
                    "source_ids": ["L_auth", "L_common", "L_billing"],
                },
            }
        )
    )
    print(f"\n  fold returned: {type(discriminating).__name__}")
    print(f"  {discriminating.statement}")

    rule("7. the trail")
    evidence = runtime.evidence_log()
    evidence.verify_chain()
    kinds: dict[str, int] = {}
    for record in evidence:
        kinds[record.kind] = kinds.get(record.kind, 0) + 1
    print(f"  {sum(kinds.values())} records, chain verified: {kinds}")
    print(f"  evidence root: {runtime.evidence_root}")
    print(f"  sandboxes:     {runtime.runtime_root}")
    print("  the second is not inside the first, and no locus held a write tool.")

    shutil.rmtree(workspace, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
