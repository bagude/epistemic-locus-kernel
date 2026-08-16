#!/usr/bin/env python3
"""Invariant tests: window, hook, grounding, state, scheduler.

These are not regression tests around an implementation. Each one names a
property the design exists to hold, and if a change makes one fail, the change
is the finding. If a rule got *stricter* and a test broke, tighten the test --
never widen the rule to make it pass. That has already happened once here:
`test_absence_is_scoped_not_global` broke when patternless absence became
non-binding, and the test was tightened rather than the rule relaxed.

    python3 tests/test_kernel.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from harness import CLASS_BIAS, WORLD_BIAS, check, equal, fixture, raises, run

from hooks import read_guard
from kernel import ground as ground_mod
from kernel import window as window_mod
from kernel.evidence import EvidenceError, EvidenceLog, assert_actor_cannot_write
from kernel.locus import (
    IllegalProjection,
    LocusSpec,
    Projection,
    Runtime,
    ScriptedExecutor,
    build_sandbox,
    run_locus,
)
from kernel.scheduler import Escalation, Policy, Scheduler, Unanswerable, decide_expansion
from kernel.state import BINDING, RETRACTED, STALE, UNGROUNDED, State
from kernel.types import (
    Ambiguity,
    Answer,
    CannotMechanize,
    Claim,
    ConfidenceRejected,
    Contradiction,
    InsufficientWindow,
    ParseError,
    PredicateProposal,
    closes_successfully,
    parse_outcome,
)

# --------------------------------------------------------------------------
# 1. the confidence rejection
# --------------------------------------------------------------------------


def test_confidence_is_rejected():
    """No self-reported confidence, at any depth, under any of its aliases.

    This is deliberate and it is not an ergonomics problem. A model that wants
    to hedge is being told to pick a different outcome kind, not to attach a
    number to this one.
    """
    for field in ("confidence", "certainty", "score", "probability", "Confidence", "my_score"):
        body = {"claims": [{"kind": "cited", "statement": "x", "source_ids": ["S1"]}], field: 0.9}
        raises(
            ConfidenceRejected,
            lambda b=body: parse_outcome({"kind": "Answer", "body": b}),
            f"top-level {field!r} was accepted",
        )

    nested = {
        "claims": [
            {
                "kind": "cited",
                "statement": "x",
                "source_ids": ["S1"],
                "meta": {"self_certainty": 0.4},
            }
        ]
    }
    raises(
        ConfidenceRejected,
        lambda: parse_outcome({"kind": "Answer", "body": nested}),
        "nested confidence field was accepted",
    )

    # And there is no slot to put one in even if the parser were bypassed.
    answer = Answer(claims=(Claim(kind="cited", statement="x", source_ids=("S1",)),))
    check(
        not any("confid" in f or "score" in f for f in answer.__dataclass_fields__),
        "Answer grew a confidence-shaped field",
    )
    raises(
        Exception,
        lambda: object.__setattr__(answer, "confidence", 0.9) or answer.__dataclass_fields__["confidence"],
        "Answer accepted a confidence field",
    )


# --------------------------------------------------------------------------
# 2. not-knowing is a peer of knowing
# --------------------------------------------------------------------------


def test_all_six_kinds_close_successfully():
    """All six outcome kinds close a locus successfully -- including the negative ones."""
    bodies = {
        "Answer": {"claims": [{"kind": "cited", "statement": "x", "source_ids": ["S1"]}]},
        "InsufficientWindow": {"requested": ["billing/invoice.py"], "reason": "not projected"},
        "Contradiction": {"statement": "a and not a", "source_ids": ["S1", "S2"]},
        "PredicateProposal": {"predicate": {"name": "line_count_equals", "source_id": "S1", "value": 3}},
        "Ambiguity": {"readings": ["log means stdout", "log means the audit file"]},
        "CannotMechanize": {"statement": "the naming is misleading", "rationale": "judgment"},
    }
    for kind, body in bodies.items():
        outcome = parse_outcome({"kind": kind, "body": body})
        check(closes_successfully(outcome), f"{kind} does not close a locus successfully")
        equal(type(outcome).__name__, kind, f"{kind} parsed to the wrong type")


# --------------------------------------------------------------------------
# 3. parse failure is never a soft answer
# --------------------------------------------------------------------------


def test_parse_failure_is_not_a_soft_answer():
    """Malformed results raise. They never degrade into a partial Answer."""
    for raw in (
        "not json at all",
        json.dumps({"kind": "Verdict", "body": {}}),
        json.dumps({"kind": "Answer", "body": {"claims": []}}),
        json.dumps({"kind": "Answer", "body": {"claims": [{"kind": "vibes", "statement": "x"}]}}),
        json.dumps({"kind": "Ambiguity", "body": {"readings": ["only one"]}}),
    ):
        raises(ParseError, lambda r=raw: parse_outcome(r), f"accepted malformed result {raw[:40]!r}")

    stack, fx = fixture()
    with stack:
        executor = ScriptedExecutor({"L_bad": "{oh no"})
        result = run_locus(fx.runtime, fx.spec("L_bad", ["auth/login.py"]), executor, fx.state)
        check(result.outcome is None, "a malformed result produced an outcome")
        check(result.parse_error is not None, "a malformed result produced no parse error")
        equal(len(fx.state.entries()), 0, "a malformed result admitted state entries")


# --------------------------------------------------------------------------
# 4. windows are frozen
# --------------------------------------------------------------------------


def test_projection_is_a_copy_and_freezes():
    """A live edit shows up as drift, never as a rewritten past window."""
    stack, fx = fixture()
    with stack:
        window_dir = fx.runtime_root / "w"
        manifest = window_mod.materialize(fx.source_root, ["auth/login.py"], window_dir)
        original = (window_dir / "auth/login.py").read_bytes()

        fx.write("auth/login.py", "def login(user):\n    log.info(user.email)\n")

        equal(
            (window_dir / "auth/login.py").read_bytes(),
            original,
            "editing the source rewrote the frozen window",
        )
        equal(window_mod.verify_projection(window_dir), [], "the frozen copy diverged from itself")

        drift = window_mod.drifted_sources(window_dir)
        equal(len(drift), 1, "the live edit was not reported as drift")
        equal(drift[0]["relpath"], "auth/login.py", "drift named the wrong source")
        equal(drift[0]["state"], "edited", "drift was not classified as an edit")
        equal(
            drift[0]["window_sha256"],
            manifest["sources"][0]["sha256"],
            "drift reported a window sha the manifest does not hold",
        )

        mode = (window_dir / "auth/login.py").stat().st_mode & 0o222
        equal(mode, 0, "the projected copy is writable")


# --------------------------------------------------------------------------
# 5. symlinks cannot widen a window
# --------------------------------------------------------------------------


def test_symlinked_source_is_refused():
    """Refused at materialization. The hook re-checks anyway; neither is redundant."""
    stack, fx = fixture()
    with stack:
        secret = fx.base / "outside" / "secrets.env"
        secret.parent.mkdir(parents=True, exist_ok=True)
        secret.write_text("TOKEN=hunter2\n", encoding="utf-8")
        (fx.source_root / "sneaky.py").symlink_to(secret)

        raises(
            window_mod.MaterializationError,
            lambda: window_mod.materialize(fx.source_root, ["sneaky.py"], fx.runtime_root / "w"),
            "a symlinked source was projected",
        )

        (fx.source_root / "linkdir").symlink_to(fx.base / "outside")
        raises(
            window_mod.MaterializationError,
            lambda: window_mod.materialize(
                fx.source_root, ["linkdir/secrets.env"], fx.runtime_root / "w2"
            ),
            "a source behind a symlinked directory was projected",
        )


# --------------------------------------------------------------------------
# 6. the frozen copy is checked against its own manifest
# --------------------------------------------------------------------------


def test_tampered_projection_is_detected():
    """`verify_projection` catches a window whose bytes stopped matching its manifest.

    Distinct from drift: drift is the world moving on, this is the record of
    the past being wrong about itself. A cited claim over a tampered projection
    is an Error, never a pass -- nothing was measured.
    """
    stack, fx = fixture()
    with stack:
        window_dir = fx.runtime_root / "w"
        manifest = window_mod.materialize(fx.source_root, ["auth/login.py"], window_dir)

        projected = window_dir / "auth/login.py"
        projected.chmod(0o600)
        projected.write_text("tampered\n", encoding="utf-8")

        divergences = window_mod.verify_projection(window_dir)
        equal(len(divergences), 1, "tampering with the frozen copy was not detected")
        equal(divergences[0]["state"], "modified", "tampering was misclassified")

        grounded = ground_mod.ground_claim(
            Claim(kind="cited", statement="login logs nothing", source_ids=("S1",)),
            window_dir,
            manifest,
        )
        equal(grounded.verdict.status, ground_mod.ERROR, "a tampered projection produced a pass")


# --------------------------------------------------------------------------
# 7. the read guard
# --------------------------------------------------------------------------


def test_hook_blocks_traversal_and_allows_window():
    """Deny by default outside `window/**`, and resolve before checking."""
    stack, fx = fixture()
    with stack:
        window_dir = fx.runtime_root / "sandbox" / "window"
        window_mod.materialize(fx.source_root, ["auth/login.py"], window_dir)
        sandbox = window_dir.parent

        allowed, reason = read_guard.decide(window_dir, ["auth/login.py"], cwd=window_dir)
        equal(allowed, read_guard.Decision.ALLOW, f"an in-window read was denied: {reason}")

        for target in (
            "../../../etc/passwd",
            "../agent.md",
            str(fx.source_root / "billing/invoice.py"),
            "auth/../../task.md",
            "/etc/hostname",
        ):
            decision, reason = read_guard.decide(window_dir, [target], cwd=window_dir)
            equal(decision, read_guard.Decision.DENY, f"escape {target!r} was allowed: {reason}")
            check("Denied, not hidden" in reason, "the denial did not say it was a denial")

        # Undeterminable target and missing window root are both denials.
        equal(read_guard.decide(window_dir, [], cwd=window_dir)[0], read_guard.Decision.DENY,
              "an undeterminable target was allowed")
        equal(read_guard.decide(None, ["auth/login.py"])[0], read_guard.Decision.DENY,
              "a missing window root was allowed")

        # End to end, as the hook actually runs.
        env = dict(os.environ)
        env["LOCUS_WINDOW_ROOT"] = str(window_dir)
        env["LOCUS_DENIAL_LOG"] = str(fx.evidence_root / "denials" / "L.jsonl")
        payload = json.dumps(
            {"tool_name": "Read", "tool_input": {"file_path": str(sandbox / "agent.md")}}
        )
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent.parent / "hooks" / "read_guard.py")],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
        )
        equal(completed.returncode, 2, "the hook did not block a read outside the window")
        emitted = json.loads(completed.stdout)
        equal(
            emitted["hookSpecificOutput"]["permissionDecision"],
            "deny",
            "the hook emitted the wrong decision",
        )
        denials = (fx.evidence_root / "denials" / "L.jsonl").read_text(encoding="utf-8")
        check(denials.strip(), "the denial was not logged")


def test_hook_blocks_symlink_escape_from_inside_window():
    """A link that appears inside the window after materialization is still refused."""
    stack, fx = fixture()
    with stack:
        window_dir = fx.runtime_root / "sandbox" / "window"
        window_mod.materialize(fx.source_root, ["auth/login.py"], window_dir)

        outside = fx.base / "outside"
        outside.mkdir(parents=True, exist_ok=True)
        (outside / "secrets.env").write_text("TOKEN=hunter2\n", encoding="utf-8")
        (window_dir / "escape").symlink_to(outside)

        decision, reason = read_guard.decide(window_dir, ["escape/secrets.env"], cwd=window_dir)
        equal(decision, read_guard.Decision.DENY, f"a symlink escape was allowed: {reason}")
        check("symlink" in reason, "the denial did not name the symlink")

        # Even the link itself, which resolves outside, is not readable.
        equal(
            read_guard.decide(window_dir, ["escape"], cwd=window_dir)[0],
            read_guard.Decision.DENY,
            "the symlink itself was readable",
        )


def test_resolve_target_survives_schema_shapes():
    """`resolve_target` is tested independently so it survives schema drift.

    The payload wrapper around it is Claude Code's and may change. This
    function is ours and must be right regardless -- an empty result means
    "could not determine", which the guard treats as a denial.
    """
    equal(read_guard.resolve_target("Read", {"file_path": "a.py"}), ["a.py"])
    equal(read_guard.resolve_target("Read", {"filePath": "a.py"}), ["a.py"])
    equal(read_guard.resolve_target("Grep", {"path": "sub", "pattern": "email"}), ["sub"])
    equal(read_guard.resolve_target("Glob", {"pattern": "/etc/*"}), ["/etc/*"])
    equal(read_guard.resolve_target("Read", {"file_path": ["a.py", "b.py"]}), ["a.py", "b.py"])
    equal(read_guard.resolve_target("Read", {}), [], "an empty input claimed a target")
    equal(read_guard.resolve_target("Read", {"file_path": ""}), [], "an empty path claimed a target")

    equal(read_guard.extract({"tool_name": "Read", "tool_input": {"file_path": "a"}}),
          ("Read", {"file_path": "a"}))
    equal(read_guard.extract({"toolName": "Read", "parameters": {"path": "a"}}),
          ("Read", {"path": "a"}))
    equal(read_guard.extract({}), ("", {}), "an empty payload invented a tool")


# --------------------------------------------------------------------------
# 8. denial patterns terminate
# --------------------------------------------------------------------------


def test_denial_pattern_terminates_and_escalates():
    """Repeated near-miss probing escalates rather than logging forever.

    Otherwise the permitted region is searchable: deny, deny, deny is a
    perfectly good oracle if nobody is counting.
    """
    stack, fx = fixture()
    with stack:
        class ProbingExecutor:
            def run(self, sandbox, prompt, *, locus_id):
                path = fx.runtime.denial_log_path(locus_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as handle:
                    for index in range(4):
                        handle.write(json.dumps({"target": f"../probe{index}"}) + "\n")
                return json.dumps(
                    {"kind": "Answer", "body": {"claims": [
                        {"kind": "cited", "statement": "nothing here", "source_ids": ["S1"]}
                    ]}}
                )

        scheduler = Scheduler(fx.runtime, fx.state, Policy(max_denials_per_locus=3))
        resolution = scheduler.pursue(fx.spec("L_probe", ["auth/login.py"]), ProbingExecutor())

        check(isinstance(resolution.result, Escalation), f"got {resolution.result!r}")
        equal(resolution.result.kind, "denial_pattern", "escalated for the wrong reason")
        equal(len(fx.state.binding()), 0, "a terminated locus still contributed binding claims")


# --------------------------------------------------------------------------
# 9. verdicts are machine-issued
# --------------------------------------------------------------------------


def test_predicate_error_is_not_a_pass():
    """Unknown predicates and failed evaluations are Error. Error is never a soft pass."""
    stack, fx = fixture()
    with stack:
        window_dir = fx.runtime_root / "w"
        manifest = window_mod.materialize(
            fx.source_root, ["auth/login.py", "common/util.py"], window_dir
        )

        for spec in (
            {"name": "shell_out", "cmd": "rm -rf /"},
            {"name": "looks_fine_to_me", "source_id": "S1"},
            {"name": "line_count_equals", "source_id": "S99", "value": 3},
            {"name": "line_count_equals", "value": 3},
            {"name": "json_field_equals", "source_id": "S1", "path": "a.b", "value": 1},
            {"name": "match_count_equals", "source_id": "S1", "pattern": "([", "value": 0},
        ):
            verdict = ground_mod.evaluate_predicate(spec, window_dir, manifest)
            equal(verdict.status, ground_mod.ERROR, f"{spec} did not error")
            check(not verdict.is_pass, f"{spec} counted as a pass")

        # The machine's verdict overrides the model's expectation, both ways.
        wrong = ground_mod.evaluate_predicate(
            {"name": "line_count_equals", "source_id": "S1", "value": 999}, window_dir, manifest
        )
        equal(wrong.status, ground_mod.FAIL, "a false predicate passed")
        equal(wrong.observed, 3, "the machine did not record what it observed")

        right = ground_mod.evaluate_predicate(
            {"name": "line_count_equals", "source_id": "S1", "value": 3}, window_dir, manifest
        )
        equal(right.status, ground_mod.PASS, "a true predicate did not pass")

        # An errored predicate does not become a binding state entry.
        grounded = ground_mod.ground_claim(
            Claim(
                kind="predicate",
                statement="three lines",
                predicate={"name": "nope", "source_id": "S1"},
            ),
            window_dir,
            manifest,
        )
        fx.state.admit("L_x", grounded, window_id=manifest["window_id"])
        equal(fx.state.entries()[0].status, UNGROUNDED, "an errored predicate became binding")
        equal(len(fx.state.binding()), 0, "an errored predicate is doing work")


# --------------------------------------------------------------------------
# 10. negatives are scoped and scanned
# --------------------------------------------------------------------------


def test_absence_is_scoped_not_global():
    """Absence is rewritten as scoped-to-window, scanned whole, and depends on everything.

    Tightened when patternless absence became non-binding: a claim nothing
    could falsify is not a verdict, so the third section below asserts
    `nonbinding` rather than the pass it used to get.
    """
    stack, fx = fixture()
    with stack:
        clean_dir = fx.runtime_root / "clean"
        clean = window_mod.materialize(
            fx.source_root, ["auth/login.py", "common/util.py"], clean_dir
        )
        claim = Claim(
            kind="absence",
            statement="no code path writes an e-mail to the log",
            predicate={"pattern": r"\.email"},
        )
        grounded = ground_mod.ground_claim(claim, clean_dir, clean)

        equal(grounded.verdict.status, ground_mod.PASS, "a true absence did not pass")
        check("[scope: window" in grounded.statement, "the absence claim was not rescoped")
        check("auth/login.py" in grounded.statement, "the scope does not name the window")
        equal(
            sorted(grounded.dependencies),
            ["S1", "S2"],
            "absence did not depend on every source in the window",
        )
        equal(
            sorted(grounded.scope["relpaths"]),
            ["auth/login.py", "common/util.py"],
            "the recorded scope is not the window",
        )

        # The same claim over a window that contains the hit is falsified, and
        # the scan covers sources the claim never cited -- it cited none.
        dirty_dir = fx.runtime_root / "dirty"
        dirty = window_mod.materialize(
            fx.source_root, ["auth/login.py", "billing/invoice.py"], dirty_dir
        )
        falsified = ground_mod.ground_claim(claim, dirty_dir, dirty)
        equal(falsified.verdict.status, ground_mod.FAIL, "an absence with a hit in the window passed")
        equal(len(falsified.verdict.observed), 1, "the scan did not report the hit")
        equal(
            falsified.verdict.observed[0]["relpath"],
            "billing/invoice.py",
            "the scan found the hit in the wrong file",
        )

        # Patternless absence is non-binding: nothing could falsify it.
        patternless = ground_mod.ground_claim(
            Claim(kind="absence", statement="nothing bad happens anywhere"), clean_dir, clean
        )
        equal(
            patternless.verdict.status,
            ground_mod.NONBINDING,
            "patternless absence produced a verdict",
        )
        equal(
            sorted(patternless.dependencies),
            ["S1", "S2"],
            "patternless absence carried an empty dependency set",
        )

        fx.state.admit("L_clean", patternless, window_id=clean["window_id"])
        equal(len(fx.state.binding()), 0, "a patternless absence is doing work")


# --------------------------------------------------------------------------
# 11. the audit trail is out of reach
# --------------------------------------------------------------------------


def test_evidence_outside_sandbox_is_enforced():
    """The evidence root must resolve outside the sandbox, symlinks included."""
    stack, fx = fixture()
    with stack:
        sandbox = fx.runtime_root / "loci" / "L" / "sandbox"
        sandbox.mkdir(parents=True, exist_ok=True)

        assert_actor_cannot_write(fx.evidence_root, sandbox)

        raises(
            EvidenceError,
            lambda: assert_actor_cannot_write(sandbox / "evidence", sandbox),
            "an evidence root inside the sandbox was accepted",
        )

        real = fx.base / "elsewhere"
        real.mkdir(parents=True, exist_ok=True)
        (sandbox / "trail").symlink_to(real)
        # Resolved before checking, so a link *into* the sandbox is fine...
        assert_actor_cannot_write(sandbox / "trail", sandbox)
        # ...and a link out of a directory that lands back inside is not.
        inside = fx.base / "points_inside"
        inside.symlink_to(sandbox / "evidence")
        raises(
            EvidenceError,
            lambda: assert_actor_cannot_write(inside, sandbox),
            "a symlink that lands inside the sandbox was accepted",
        )


def test_evidence_log_is_append_only():
    """The chain makes a violation of append-only detectable, not impossible."""
    stack, fx = fixture()
    with stack:
        log = EvidenceLog(fx.evidence_root / "evidence.jsonl")
        log.append("projection", locus_id="L_a", window_id="W-1")
        log.append("grounding", locus_id="L_a", verdict="pass")
        log.append("outcome", locus_id="L_a", kind="Answer")
        log.verify_chain()
        equal(len(log.records()), 3, "records went missing")

        lines = log.path.read_text(encoding="utf-8").splitlines()
        edited = json.loads(lines[1])
        edited["payload"]["verdict"] = "fail"
        lines[1] = json.dumps(edited, sort_keys=True, separators=(",", ":"))
        log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        raises(EvidenceError, log.verify_chain, "an edited record passed verification")

        log.path.write_text("\n".join(lines[:1]) + "\n", encoding="utf-8")
        log.verify_chain()  # a truncated prefix is still a valid prefix...
        equal(len(log.records()), 1, "truncation was not visible in the record count")


# --------------------------------------------------------------------------
# 12. claims can be withdrawn
# --------------------------------------------------------------------------


def test_retraction_and_staleness():
    """Append-only retraction plus drift-driven staleness. Nothing is mutated."""
    stack, fx = fixture()
    with stack:
        window_dir = fx.runtime_root / "w"
        manifest = window_mod.materialize(
            fx.source_root, ["auth/login.py", "common/util.py"], window_dir
        )

        cited = ground_mod.ground_claim(
            Claim(kind="cited", statement="login logs an attempt", source_ids=("S1",)),
            window_dir,
            manifest,
        )
        absent = ground_mod.ground_claim(
            Claim(kind="absence", statement="no e-mail in the log", predicate={"pattern": r"\.email"}),
            window_dir,
            manifest,
        )
        cited_id = fx.state.admit("L_a", cited, window_id=manifest["window_id"], index=0)
        absent_id = fx.state.admit("L_a", absent, window_id=manifest["window_id"], index=1)
        equal(len(fx.state.binding()), 2, "grounded claims were not admitted")

        fx.state.retract(cited_id, reason="the model withdrew it")
        equal(fx.state.by_id(cited_id).status, RETRACTED, "retraction did not take")
        equal(len(fx.state.binding()), 1, "a retracted claim is still binding")

        # A live edit stales every entry that depends on the edited source.
        fx.write("common/util.py", "def redact(value):\n    return value.email\n")
        drift = window_mod.drifted_sources(window_dir)
        equal(len(drift), 1, "the edit was not detected")

        staled = fx.state.mark_stale(
            [f"L_a:{record['source_id']}" for record in drift], reason="source drifted"
        )
        check(absent_id in staled, "the absence claim was not staled by drift to a window source")
        equal(fx.state.by_id(absent_id).status, STALE, "staleness did not take")
        equal(len(fx.state.binding()), 0, "a stale claim is still binding")

        # Append-only: history survives, nothing was rewritten.
        kinds = [record.kind for record in fx.state.log]
        equal(kinds, ["admit", "admit", "retract", "stale"], "the log was rewritten, not appended to")
        check(
            any(event["event"] == "retract" for event in fx.state.by_id(cited_id).history),
            "the reason the claim was ever held did not survive",
        )


# --------------------------------------------------------------------------
# 13. the scheduler is not a model
# --------------------------------------------------------------------------


def test_expansion_budget_yields_unanswerable():
    """A denied expansion reaches a human as `Unanswerable`, never as a retry.

    And the loci that asked closed successfully: `InsufficientWindow` costs
    the locus nothing, it costs the *inquiry* a budget unit.
    """
    stack, fx = fixture()
    with stack:
        asking = json.dumps(
            {
                "kind": "InsufficientWindow",
                "body": {"requested": ["billing/invoice.py"], "reason": "cannot see billing"},
            }
        )
        executor = ScriptedExecutor(
            {"L_a": asking, "L_a+1": asking, "L_a+2": asking}
        )
        policy = Policy(max_expansions=1, expansion_prefixes=("billing/", "common/"))
        scheduler = Scheduler(fx.runtime, fx.state, policy)
        resolution = scheduler.pursue(fx.spec("L_a", ["auth/login.py"]), executor)

        check(isinstance(resolution.result, Unanswerable), f"got {resolution.result!r}")
        equal(resolution.result.expansions_used, 1, "the budget was not spent as declared")
        equal(len(resolution.loci), 2, "the scheduler ran the wrong number of loci")
        for locus in resolution.loci:
            check(
                isinstance(locus.outcome, InsufficientWindow),
                "a locus was recorded as anything but successfully closed",
            )
        # The second locus really did get a wider window.
        equal(
            sorted(window_mod.relpaths(resolution.loci[1].manifest)),
            ["auth/login.py", "billing/invoice.py"],
            "the granted expansion was not projected",
        )

        # Policy is arithmetic over frozen numbers and prefixes, evaluable alone.
        equal(
            decide_expansion(policy, ["billing/invoice.py"], ["auth/login.py"], 1).granted,
            False,
            "the budget ceiling did not bind",
        )
        equal(
            decide_expansion(
                policy, ["/etc/passwd", "../x", "secrets/keys.txt"], ["auth/login.py"], 0
            ).granted,
            False,
            "expansion escaped the declared prefixes",
        )
        equal(
            decide_expansion(policy, ["auth/login.py"], ["auth/login.py"], 0).granted,
            False,
            "re-requesting an already-projected source counted as an expansion",
        )


# --------------------------------------------------------------------------
# 14. projections may withhold arguments, not evidence
# --------------------------------------------------------------------------


def test_illegal_projection_withholding_is_refused():
    """Withholding evidence manufactures disagreement carrying no information."""
    Projection(withheld=("reasoning_trace", "prior_conclusions", "machine_verdict")).check()

    for illegal in ("sources", "window", "evidence", "sha256"):
        raises(
            IllegalProjection,
            lambda w=illegal: Projection(withheld=(w,)).check(),
            f"withholding {illegal!r} was permitted",
        )

    stack, fx = fixture()
    with stack:
        spec = LocusSpec(
            locus_id="L_bad",
            task="anything",
            source_root=fx.source_root,
            relpaths=("auth/login.py",),
            projection=Projection(withheld=("sources",)),
        )
        raises(
            IllegalProjection,
            lambda: build_sandbox(fx.runtime, spec),
            "an illegal projection was materialized",
        )


# --------------------------------------------------------------------------
# 15. bias is static and task-free
# --------------------------------------------------------------------------


def test_compiled_bias_carries_no_task():
    """`agent.md` is world bias + class bias. The task arrives elsewhere.

    Structural, not textual: `compile_bias` has no parameter for a task. The
    heading check is a tripwire for the ordinary leak -- someone pasting the
    question into the standing instructions.
    """
    from kernel.locus import LocusError, compile_bias

    compiled = compile_bias(WORLD_BIAS, CLASS_BIAS)
    check(WORLD_BIAS in compiled and CLASS_BIAS in compiled, "the bias was not compiled in")

    raises(
        LocusError,
        lambda: compile_bias(WORLD_BIAS, CLASS_BIAS + "\n\n## Task\n\nFind the PII leak.\n"),
        "a task in the class bias was compiled into agent.md",
    )

    stack, fx = fixture()
    with stack:
        sandbox, _ = build_sandbox(fx.runtime, fx.spec("L_a", ["auth/login.py"]))
        agent = (sandbox / "agent.md").read_text(encoding="utf-8")
        task = (sandbox / "task.md").read_text(encoding="utf-8")
        check("does the log leak e-mail?" in task, "the task was not delivered")
        check("does the log leak e-mail?" not in agent, "the task leaked into the compiled bias")

        # Two loci of the same class get byte-identical bias, so a disagreement
        # between them is about evidence and never about instructions.
        other, _ = build_sandbox(fx.runtime, fx.spec("L_b", ["common/util.py"], task="a different question"))
        equal(
            (other / "agent.md").read_bytes(),
            (sandbox / "agent.md").read_bytes(),
            "two loci of the same class got different bias",
        )


# --------------------------------------------------------------------------
# 16. a locus closes into the shared state
# --------------------------------------------------------------------------


def test_run_locus_admits_grounded_claims_once():
    """`run_locus` admits when the branch closes. It is the only admitter.

    The fold downstream reads these entries and must never admit them again;
    that trap has its own test in `tests/test_fold.py`.
    """
    stack, fx = fixture()
    with stack:
        executor = ScriptedExecutor(
            {
                "L_a": {
                    "kind": "Answer",
                    "body": {
                        "claims": [
                            {
                                "kind": "cited",
                                "statement": "login writes only a fixed string",
                                "source_ids": ["S1"],
                            },
                            {
                                "kind": "absence",
                                "statement": "no e-mail reaches the log",
                                "predicate": {"pattern": r"\.email"},
                            },
                            {
                                "kind": "nonmechanizable",
                                "statement": "the module names are misleading",
                            },
                        ]
                    },
                }
            }
        )
        result = run_locus(
            fx.runtime, fx.spec("L_a", ["auth/login.py", "common/util.py"]), executor, fx.state
        )

        equal(result.kind, "Answer", "the locus did not close as an Answer")
        equal(len(result.grounded), 3, "not every claim was grounded")
        equal(len(fx.state.entries()), 3, "not every grounded claim was admitted")
        equal(len(fx.state.binding()), 2, "the wrong number of claims are binding")

        statuses = {entry.kind: entry.status for entry in fx.state.entries()}
        equal(statuses["nonmechanizable"], "nonbinding", "judgment was admitted as evidence")

        # Dependencies are locus-qualified: `S1` is meaningless globally.
        deps = {dep for entry in fx.state.entries() for dep in entry.dependencies}
        check(all(dep.startswith("L_a:") for dep in deps), f"unqualified dependencies: {deps}")

        # The trail is complete and outside the sandbox.
        evidence = fx.runtime.evidence_log()
        evidence.verify_chain()
        kinds = [record.kind for record in evidence]
        equal(kinds.count("projection"), 1, "the projection was not logged")
        equal(kinds.count("grounding"), 3, "not every grounding was logged")
        check(not str(evidence.path).startswith(str(result.sandbox)), "the trail is inside the sandbox")


if __name__ == "__main__":
    raise SystemExit(run(dict(globals()), "kernel invariants"))
