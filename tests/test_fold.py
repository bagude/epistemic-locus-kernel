#!/usr/bin/env python3
"""Composition invariants.

Two of these tests exist because the worked example exposed the defects first
and the fixes needed somewhere to live: `test_fold_does_not_readmit_branch_claims`
and `test_divergent_sha_is_detected_and_stales_dependents`. Both failures were
of the same shape -- the mechanism existed and was not wired to the thing that
had to call it.

    python3 tests/test_fold.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from harness import check, equal, fixture, raises, run

from kernel import fold as fold_mod
from kernel import ground as ground_mod
from kernel import window as window_mod
from kernel.locus import ScriptedExecutor, run_locus
from kernel.types import Claim


def answer(*claims) -> str:
    return json.dumps({"kind": "Answer", "body": {"claims": list(claims)}})


def absence_claim(statement: str, pattern: str | None = None) -> dict:
    claim = {"kind": "absence", "statement": statement}
    if pattern is not None:
        claim["predicate"] = {"pattern": pattern}
    return claim


EMAIL = r"\.email"


def three_branches(fx, *, edit_between: bool = False):
    """The pii_audit shape: two clean windows, one that contains the hit.

    `L_auth` and `L_common` both truthfully assert absence *within their own
    windows*. Neither was projected `billing/invoice.py`, which is the one file
    that would refute the claim they are being asked to make about the
    repository. Neither can detect that from the inside.
    """
    executor = ScriptedExecutor(
        {
            "L_auth": answer(
                absence_claim("no e-mail reaches the log", EMAIL),
                {"kind": "cited", "statement": "login logs a fixed string", "source_ids": ["S1"]},
            ),
            "L_common": answer(absence_claim("no e-mail reaches the log", EMAIL)),
            "L_billing": answer(
                {
                    "kind": "cited",
                    "statement": "invoice.send interpolates user.email into a log line",
                    "source_ids": ["S1"],
                }
            ),
        }
    )

    auth = run_locus(
        fx.runtime, fx.spec("L_auth", ["auth/login.py", "common/util.py"]), executor, fx.state
    )
    if edit_between:
        # A live source edit between two spawns. The branches are windowed on
        # different bytes of the same path and neither of them knows it.
        fx.write("common/util.py", "def redact(value):\n    return value.email\n")
    common = run_locus(
        fx.runtime, fx.spec("L_common", ["common/util.py", "common/config.py"]), executor, fx.state
    )
    billing = run_locus(fx.runtime, fx.spec("L_billing", ["billing/invoice.py"]), executor, fx.state)
    return [auth, common, billing]


def fold_of(fx, results, fold_id: str = "F_1"):
    sandbox = fx.runtime_root / "folds" / fold_id / "sandbox"
    sandbox.mkdir(parents=True, exist_ok=True)
    fold_window = fold_mod.build_fold_window(sandbox, results)
    return fold_window, fold_mod.collect_branches(fold_window)


# --------------------------------------------------------------------------
# 1
# --------------------------------------------------------------------------


def test_fold_window_requires_manifests():
    """A branch with `result.json` and no `window.json` is refused, not degraded.

    Without the manifests the fold cannot see that `W_A != W_B`, and every
    check that depends on knowing which window a result is about silently
    becomes a check about nothing. A result whose scope is unknown has no
    scope, and a negative with no scope is a global negative.
    """
    stack, fx = fixture()
    with stack:
        results = three_branches(fx)
        fold_window, branches = fold_of(fx, results)
        equal(len(branches), 3, "not every branch was collected")
        equal(
            [branch.locus_id for branch in branches],
            ["L_auth", "L_billing", "L_common"],
            "branches were collected in an unexpected order",
        )

        (fold_window / "L_common" / window_mod.MANIFEST_NAME).unlink()
        raises(
            fold_mod.FoldError,
            lambda: fold_mod.collect_branches(fold_window),
            "a manifest-less branch was folded anyway",
        )

        # And the manifests really do distinguish the windows.
        _, fresh = fold_of(fx, results, fold_id="F_2")
        ids = {branch.locus_id: branch.window_id for branch in fresh}
        equal(len(set(ids.values())), 3, f"three different windows share ids: {ids}")


# --------------------------------------------------------------------------
# 2
# --------------------------------------------------------------------------


def test_fold_does_not_readmit_branch_claims():
    """`run_locus` admits when a branch closes. `mechanical_fold` never re-admits.

    Re-admission is how one finding becomes two: the fold reads the branch
    artifacts, sees the same claims again, and adds them. Nothing downstream
    can tell the difference between one branch that found a thing and two that
    independently did.
    """
    stack, fx = fixture()
    with stack:
        results = three_branches(fx)

        before = [record.kind for record in fx.state.log]
        admits_before = before.count("admit")
        entries_before = {entry.entry_id for entry in fx.state.entries()}
        equal(admits_before, 4, "branch claims were not admitted at branch close")

        _, branches = fold_of(fx, results)
        fold_mod.mechanical_fold(branches, fx.state)

        after = [record.kind for record in fx.state.log]
        equal(after.count("admit"), admits_before, "the fold re-admitted branch claims")
        equal(
            {entry.entry_id for entry in fx.state.entries()},
            entries_before,
            "the fold created state entries",
        )
        check(
            set(after[len(before):]) <= {"stale", "invalidate"},
            f"the fold appended something other than invalidation: {after[len(before):]}",
        )

        # Structural, not incidental: the module has no call to state.admit.
        source = Path(fold_mod.__file__).read_text(encoding="utf-8")
        check("state.admit(" not in source, "kernel/fold.py grew a call to state.admit")


# --------------------------------------------------------------------------
# 3
# --------------------------------------------------------------------------


def test_divergent_sha_is_detected_and_stales_dependents():
    """Divergence found by the machine, and *propagated* to the dependents.

    `mark_stale` existing is not the same as it being called. The original
    defect was exactly this: the divergent sha was detected, logged, and the
    claims resting on it went on counting as binding.
    """
    stack, fx = fixture()
    with stack:
        results = three_branches(fx, edit_between=True)
        # Three, not four: the edit put `.email` into the bytes `L_common` was
        # windowed on, so its absence claim was already falsified at branch
        # close by its own grounding. That is the mechanism working one layer
        # earlier, not a fold result.
        equal(len(fx.state.binding()), 3, "branch claims did not close as expected")

        _, branches = fold_of(fx, results)
        conflicts = fold_mod.divergent_evidence(branches)
        equal(len(conflicts), 1, f"the divergence was not detected: {conflicts}")
        equal(conflicts[0]["relpath"], "common/util.py", "the wrong path was reported")
        equal(len(conflicts[0]["shas"]), 2, "two different shas were not reported as two")

        residue = fold_mod.mechanical_fold(branches, fx.state)
        equal(len(residue.contradictions), 1, "the contradiction did not reach the residue")
        check(residue.staled_entries, "nothing was staled by a detected divergence")

        # Staleness follows the dependency edges and nothing else. L_auth's
        # absence claim depends on every source in its window -- including the
        # one that drifted -- so it goes stale. Its cited claim names only
        # auth/login.py, which did not drift, and stays binding. Staling the
        # whole locus would be cheap and wrong: it would make drift anywhere
        # look like drift everywhere, and the scoping is the point.
        auth = {e.entry_id: e for e in fx.state.entries() if e.locus_id == "L_auth"}
        equal(len(auth), 2, "L_auth did not admit two claims")
        equal(auth["L_auth#0"].kind, "absence", "the first admitted claim is not the absence claim")
        equal(auth["L_auth#0"].status, "stale", "an absence over a drifted window is still binding")
        equal(
            auth["L_auth#1"].status,
            "binding",
            "a claim that did not depend on the drifted source was staled anyway",
        )

        binding_ids = {entry.entry_id for entry in fx.state.binding()}
        check("L_auth#0" not in binding_ids, "a negative resting on divergent evidence is doing work")

        # Staleness is not deletion. The claim and its reason are still there.
        check(fx.state.stale(), "the staled claims vanished instead of being marked")


# --------------------------------------------------------------------------
# 4
# --------------------------------------------------------------------------


def test_absence_union_is_the_union_and_nothing_wider():
    """`absence(x,W_A) and absence(x,W_B) |- absence(x, W_A u W_B)`. Nothing wider.

    This is the failure the whole design exists to catch: two branches making
    a fluent claim that is true of their windows and false of the world.
    """
    stack, fx = fixture()
    with stack:
        results = three_branches(fx)
        _, branches = fold_of(fx, results)
        unions = fold_mod.absence_unions(branches)

        equal(len(unions), 1, f"expected one absence pattern, got {unions}")
        union = unions[0]
        equal(union["pattern"], EMAIL, "the union was computed for the wrong pattern")
        equal(sorted(union["asserted_by"]), ["L_auth", "L_common"], "the wrong branches asserted it")
        equal(
            sorted(union["member_loci"]),
            ["L_auth", "L_common"],
            "a clean branch was excluded from the union",
        )

        scope = set(union["scope_relpaths"])
        equal(
            sorted(scope),
            ["auth/login.py", "common/config.py", "common/util.py"],
            "the union is not the union of the member windows",
        )
        check("billing/invoice.py" not in scope, "the union reached past its member windows")

        # Every path in the union came from a member window; none was invented.
        member_paths = set()
        for branch in branches:
            if branch.locus_id in union["member_loci"]:
                member_paths.update(branch.relpaths)
        check(scope <= member_paths, f"the union exceeded its members: {scope - member_paths}")


# --------------------------------------------------------------------------
# 5
# --------------------------------------------------------------------------


def test_absence_union_is_falsified_by_the_one_window_with_the_hit():
    """One branch that can see the file refutes the wider claim -- mechanically.

    No model is asked. `L_billing` never claimed anything about absence; its
    window simply contains a match, and that is enough.
    """
    stack, fx = fixture()
    with stack:
        results = three_branches(fx)
        _, branches = fold_of(fx, results)
        union = fold_mod.absence_unions(branches)[0]

        equal(union["status"], "falsified", "the union was not falsified")
        equal(
            [record["locus_id"] for record in union["falsified_by"]],
            ["L_billing"],
            "the falsifier was not identified",
        )
        equal(
            union["falsified_by"][0]["hits"][0]["relpath"],
            "billing/invoice.py",
            "the falsifying hit was located in the wrong file",
        )
        check("falsified beyond that union" in union["statement"], "the statement hides the falsification")

        # The member branches keep their scoped claims: they were true of their
        # windows and still are. What is false is the wider claim, which none
        # of them was entitled to make.
        residue = fold_mod.mechanical_fold(branches, fx.state)
        for entry in fx.state.entries():
            if entry.kind == "absence":
                equal(
                    entry.status,
                    "binding",
                    f"{entry.entry_id} was invalidated for a claim it never made",
                )
        equal(residue.invalidated_entries, (), "a truthful scoped negative was invalidated")

    # A branch whose *own* window scans dirty at the fold is a different
    # matter. That happens when the window it was grounded against is not the
    # window projected here -- the branch closed as binding against bytes that
    # have since moved. The fold re-scans and invalidates; it does not re-admit
    # and it does not quietly drop the entry.
    stack, fx = fixture()
    with stack:
        results = three_branches(fx, edit_between=True)
        dirty_window = fx.runtime_root / "loci" / "L_common" / "sandbox" / "window"
        manifest = window_mod.read_manifest(dirty_window)
        stale_pass = ground_mod.GroundedClaim(
            claim=Claim(kind="absence", statement="no e-mail", predicate={"pattern": EMAIL}),
            verdict=ground_mod.Verdict(
                status=ground_mod.PASS, detail="grounded against the pre-edit window"
            ),
            dependencies=window_mod.source_ids(manifest),
        )
        entry_id = fx.state.admit("L_common", stale_pass, window_id=manifest["window_id"], index=9)
        equal(fx.state.by_id(entry_id).status, "binding", "the setup did not admit the claim")

        _, rescanned = fold_of(fx, results, fold_id="F_3")
        residue = fold_mod.mechanical_fold(rescanned, fx.state)
        check(entry_id in residue.invalidated_entries, "a self-falsified absence survived the fold")
        equal(fx.state.by_id(entry_id).status, "invalid", "invalidation did not take")


# --------------------------------------------------------------------------
# 6
# --------------------------------------------------------------------------


def test_patternless_absence_is_nonbinding_at_the_fold():
    """Unfalsifiable is not a verdict, and a fold does not launder it into one."""
    stack, fx = fixture()
    with stack:
        executor = ScriptedExecutor(
            {
                "L_vague": answer(absence_claim("nothing bad happens anywhere")),
                "L_scoped": answer(absence_claim("no e-mail reaches the log", EMAIL)),
            }
        )
        vague = run_locus(fx.runtime, fx.spec("L_vague", ["auth/login.py"]), executor, fx.state)
        scoped = run_locus(fx.runtime, fx.spec("L_scoped", ["common/util.py"]), executor, fx.state)

        equal(len(fx.state.binding()), 1, "a patternless absence was admitted as binding")

        _, branches = fold_of(fx, [vague, scoped])
        residue = fold_mod.mechanical_fold(branches, fx.state)

        patternless = [n for n in residue.nonbinding if n["locus_id"] == "L_vague"]
        equal(len(patternless), 1, "the patternless absence did not reach the residue")
        check("falsify" in patternless[0]["reason"], "the reason does not say why it is non-binding")

        # It contributes no pattern, so it enters no union.
        patterns = [union["pattern"] for union in residue.absence_unions]
        equal(patterns, [EMAIL], f"a patternless claim produced a union: {patterns}")

        # And it is still non-binding after composition.
        vague_entry = [e for e in fx.state.entries() if e.locus_id == "L_vague"][0]
        equal(vague_entry.status, "nonbinding", "composition upgraded an unfalsifiable claim")


# --------------------------------------------------------------------------
# 7
# --------------------------------------------------------------------------


def test_nonmechanizable_is_never_upgraded_by_composition():
    """Three branches saying the same judgment is three judgments, not evidence.

    Agreement between loci is not corroboration when the thing agreed on was
    never checkable. Counting it would be the averaging this fold refuses.
    """
    stack, fx = fixture()
    with stack:
        judgment = "the module boundaries are misleading about where PII flows"
        executor = ScriptedExecutor(
            {
                "L_a": answer({"kind": "nonmechanizable", "statement": judgment}),
                "L_b": answer({"kind": "nonmechanizable", "statement": judgment}),
                "L_c": json.dumps(
                    {"kind": "CannotMechanize", "body": {"statement": judgment, "rationale": "taste"}}
                ),
            }
        )
        results = [
            run_locus(fx.runtime, fx.spec("L_a", ["auth/login.py"]), executor, fx.state),
            run_locus(fx.runtime, fx.spec("L_b", ["common/util.py"]), executor, fx.state),
            run_locus(fx.runtime, fx.spec("L_c", ["common/config.py"]), executor, fx.state),
        ]

        equal(len(fx.state.binding()), 0, "judgment was admitted as evidence")

        _, branches = fold_of(fx, results)
        residue = fold_mod.mechanical_fold(branches, fx.state)

        equal(len(residue.nonbinding), 3, f"not every judgment reached the residue: {residue.nonbinding}")
        check(
            all("non-binding" in record["reason"] for record in residue.nonbinding),
            "a judgment lost its non-binding marking",
        )
        equal(len(fx.state.binding()), 0, "three agreeing judgments became evidence")
        equal(
            {entry.status for entry in fx.state.entries()},
            {"nonbinding"},
            "composition upgraded a non-mechanizable claim",
        )


# --------------------------------------------------------------------------
# 8
# --------------------------------------------------------------------------


def test_answer_is_inadmissible_at_a_fold():
    """Given `Answer` a composer reconciles. The job is to discriminate.

    The residue handed to the model is exactly the material that a model with
    permission to answer will smooth over -- so it does not get the permission.
    """
    stack, fx = fixture()
    with stack:
        raises(
            fold_mod.Inadmissible,
            lambda: fold_mod.parse_fold_outcome(
                answer({"kind": "cited", "statement": "no leak anywhere", "source_ids": ["S1"]})
            ),
            "a fold was allowed to answer",
        )

        for kind, body in (
            ("Contradiction", {"statement": "W_auth and W_billing disagree"}),
            ("Ambiguity", {"readings": ["log means stdout", "log means the audit sink"]}),
            (
                "PredicateProposal",
                {"predicate": {"name": "match_count_equals", "pattern": EMAIL, "value": 0}},
            ),
        ):
            outcome = fold_mod.parse_fold_outcome(json.dumps({"kind": kind, "body": body}))
            equal(type(outcome).__name__, kind, f"{kind} was refused at a fold")

        # The two kinds that close a *locus* by describing its own limits do
        # not close a fold: a fold that could not see enough is a scheduling
        # fact about the branches, not a return value.
        for kind, body in (
            ("InsufficientWindow", {"requested": ["billing/invoice.py"]}),
            ("CannotMechanize", {"statement": "judgment"}),
        ):
            raises(
                fold_mod.Inadmissible,
                lambda k=kind, b=body: fold_mod.parse_fold_outcome(json.dumps({"kind": k, "body": b})),
                f"{kind} was admitted at a fold",
            )

        # The residue a real fold hands to a model carries the discriminating
        # material and no invitation to summarise it.
        results = three_branches(fx)
        _, branches = fold_of(fx, results)
        residue = fold_mod.mechanical_fold(branches, fx.state)
        check(not residue.is_empty(), "the fold produced nothing to discriminate between")
        payload = residue.as_dict()
        equal(
            sorted(payload),
            [
                "absence_unions",
                "branch_windows",
                "contradictions",
                "invalidated_entries",
                "nonbinding",
                "open_questions",
                "staled_entries",
            ],
            "the residue shape changed",
        )
        check(payload["branch_windows"], "the residue hides which windows produced it")


if __name__ == "__main__":
    raise SystemExit(run(dict(globals()), "composition invariants"))
