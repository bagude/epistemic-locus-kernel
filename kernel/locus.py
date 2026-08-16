"""Locus construction: bias compilation, projection legality, executors, run.

A locus is one disposable branch of an inquiry. It gets a frozen window, a
static bias, and a task; it returns exactly one outcome. It does not see its
siblings and they do not see it.

Three separable things live here on purpose:

* **bias compilation** -- static, task-free, identical for every locus of the
  class. `agent.md` is world bias + class bias and nothing else.
* **projection legality** -- what may be withheld from a locus. Arguments may
  be withheld; evidence may not.
* **execution** -- the only place that knows anything about a particular
  runner. `ClaudeCodeExecutor` is quarantined interface knowledge.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from kernel import ground as ground_mod
from kernel import window as window_mod
from kernel.evidence import EvidenceLog, assert_actor_cannot_write
from kernel.ground import GroundedClaim
from kernel.paths import resolve
from kernel.state import State
from kernel.types import Answer, Outcome, ParseError, kind_of, parse_outcome

WINDOW_DIRNAME = "window"
RESULT_NAME = "result.json"
AGENT_NAME = "agent.md"
TASK_NAME = "task.md"


class LocusError(Exception):
    """A locus could not be lawfully constructed."""


class IllegalProjection(LocusError):
    """A projection tried to withhold something that is not withholdable."""


# --------------------------------------------------------------------------
# Bias compilation
# --------------------------------------------------------------------------

# A tripwire, not a proof. It catches the ordinary way a task leaks into a
# bias -- someone pastes the question into the standing instructions -- and it
# cannot catch a task written as prose. The structural guarantee is that
# `compile_bias` has no parameter for a task and writes only the two biases.
_TASK_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*(the\s+)?task\b", re.I | re.M)


def assert_no_task(text: str, what: str) -> None:
    if _TASK_HEADING.search(text):
        raise LocusError(
            f"{what} contains a task section; bias is static and task-free. "
            "The task arrives in task.md and the runtime prompt."
        )


def compile_bias(world_bias: str, class_bias: str) -> str:
    """Compile the world bias and the locus-class bias into `agent.md`.

    Neither input may contain a task, and this function takes no task argument,
    so a compiled bias is identical across every locus of the class and across
    every inquiry. Two loci that disagree therefore disagree about evidence,
    not about instructions.
    """
    assert_no_task(world_bias, "world bias")
    assert_no_task(class_bias, "class bias")
    return (
        "<!-- compiled by kernel.locus.compile_bias; static, task-free -->\n\n"
        + world_bias.rstrip()
        + "\n\n---\n\n"
        + class_bias.rstrip()
        + "\n"
    )


# --------------------------------------------------------------------------
# Projection legality
# --------------------------------------------------------------------------

# Withholding an *argument* changes what a locus is told to think. Withholding
# *evidence* changes what the world looks like to it, which manufactures
# disagreement carrying no information about the world -- and lets you dial
# projection entropy arbitrarily high by withholding more.
WITHHOLDABLE = frozenset(
    {
        "reasoning_trace",
        "prior_conclusions",
        "author_identity",
        "supporting_argument",
        "machine_verdict",
    }
)


@dataclass(frozen=True)
class Projection:
    withheld: tuple[str, ...] = ()

    def check(self) -> "Projection":
        illegal = sorted(set(self.withheld) - WITHHOLDABLE)
        if illegal:
            raise IllegalProjection(
                f"cannot withhold {illegal}; only {sorted(WITHHOLDABLE)} may be withheld. "
                "Withholding evidence manufactures disagreement that carries no "
                "information about the world."
            )
        return self


# --------------------------------------------------------------------------
# Executors
# --------------------------------------------------------------------------


class Executor(Protocol):
    def run(self, sandbox: Path, prompt: str, *, locus_id: str) -> str: ...


class ScriptedExecutor:
    """Deterministic executor. Used by the tests and the worked example.

    Keeping a scripted executor in the kernel is not a testing convenience --
    it is how every invariant here is exercised without a model in the loop.
    If an invariant needs a model to demonstrate it, it is not an invariant.
    """

    def __init__(
        self,
        results: Mapping[str, str | Mapping[str, Any] | Callable[[Path], Any]],
    ) -> None:
        self.results = dict(results)
        self.calls: list[str] = []

    def run(self, sandbox: Path, prompt: str, *, locus_id: str) -> str:
        self.calls.append(locus_id)
        if locus_id not in self.results:
            raise LocusError(f"ScriptedExecutor has no result for locus {locus_id!r}")
        value = self.results[locus_id]
        if callable(value):
            value = value(sandbox)
        if isinstance(value, (str, bytes)):
            return value if isinstance(value, str) else value.decode("utf-8")
        return json.dumps(value)


class ClaudeCodeExecutor:
    """UNVERIFIED SURFACE. Claude Code CLI interface, not kernel law.

    Every assumption about flag names, settings schema and ambient-suppression
    environment variables is confined to this class on purpose, so that a
    schema change breaks one file. `kernel.paths`, `kernel.window` and
    `hooks.read_guard.resolve_target` are unit tested independently and survive
    drift here.

    Verify `settings()` and `argv()` against your installed version before
    trusting a live run. Report a mismatch rather than guessing a flag name --
    a wrong flag that is silently ignored produces a locus with no read guard,
    which looks exactly like a locus that behaved.
    """

    #: Tools this locus class may hold. All three are information-bearing and
    #: all three are gated by the hook. Adding a write tool invalidates the
    #: containment argument rather than extending it.
    ALLOWED_TOOLS = ("Read", "Glob", "Grep")

    def __init__(
        self,
        executable: str = "claude",
        *,
        hook_path: str | os.PathLike[str] | None = None,
        model: str | None = None,
    ) -> None:
        self.executable = executable
        self.hook_path = Path(hook_path) if hook_path else Path("hooks/read_guard.py")
        self.model = model

    def settings(self, sandbox: Path) -> dict[str, Any]:
        """PreToolUse hook wiring. UNVERIFIED -- check against your install."""
        return {
            "permissions": {
                "allow": [f"{tool}(*)" for tool in self.ALLOWED_TOOLS],
                "deny": ["Bash", "Write", "Edit", "WebFetch", "WebSearch"],
            },
            "hooks": {
                "PreToolUse": [
                    {
                        "matcher": "|".join(self.ALLOWED_TOOLS),
                        "hooks": [
                            {
                                "type": "command",
                                "command": f"python3 {self.hook_path}",
                            }
                        ],
                    }
                ]
            },
        }

    def env(self, sandbox: Path, evidence_path: Path) -> dict[str, str]:
        """Ambient suppression + hook wiring. UNVERIFIED switch names."""
        environment = dict(os.environ)
        environment.update(
            {
                "LOCUS_WINDOW_ROOT": str(sandbox / WINDOW_DIRNAME),
                "LOCUS_DENIAL_LOG": str(evidence_path),
                # Suppression of ambient project context so the locus sees its
                # window and nothing else. Confirm the real switches.
                "CLAUDE_DISABLE_PROJECT_CONTEXT": "1",
                "CLAUDE_DISABLE_USER_MEMORY": "1",
            }
        )
        return environment

    def argv(self, sandbox: Path, prompt: str) -> list[str]:
        """UNVERIFIED flag names."""
        args = [
            self.executable,
            "--print",
            "--settings",
            str(sandbox / "settings.json"),
            "--append-system-prompt",
            str(sandbox / AGENT_NAME),
        ]
        if self.model:
            args += ["--model", self.model]
        return args + [prompt]

    def run(self, sandbox: Path, prompt: str, *, locus_id: str) -> str:
        import subprocess

        (sandbox / "settings.json").write_text(
            json.dumps(self.settings(sandbox), indent=2), encoding="utf-8"
        )
        evidence_path = sandbox.parent / "denials.jsonl"
        completed = subprocess.run(  # noqa: S603 - quarantined interface surface
            self.argv(sandbox, prompt),
            cwd=str(sandbox),
            env=self.env(sandbox, evidence_path),
            capture_output=True,
            text=True,
            check=False,
        )
        result_path = sandbox / RESULT_NAME
        if result_path.is_file():
            return result_path.read_text(encoding="utf-8")
        return completed.stdout


# --------------------------------------------------------------------------
# Running a locus
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LocusSpec:
    locus_id: str
    task: str
    source_root: Path
    relpaths: tuple[str, ...]
    projection: Projection = field(default_factory=Projection)


@dataclass(frozen=True)
class LocusResult:
    locus_id: str
    sandbox: Path
    window_dir: Path
    manifest: Mapping[str, Any]
    outcome: Outcome | None
    grounded: tuple[GroundedClaim, ...] = ()
    entry_ids: tuple[str, ...] = ()
    parse_error: str | None = None
    denials: int = 0
    terminated: str | None = None

    @property
    def closed(self) -> bool:
        return self.outcome is not None and self.terminated is None

    @property
    def kind(self) -> str | None:
        return kind_of(self.outcome) if self.outcome is not None else None


@dataclass(frozen=True)
class Runtime:
    """Where loci live and where the audit trail lives -- deliberately apart."""

    runtime_root: Path
    evidence_root: Path
    world_bias: str = ""
    class_bias: str = ""

    def sandbox_for(self, locus_id: str) -> Path:
        return self.runtime_root / "loci" / locus_id / "sandbox"

    def evidence_log(self) -> EvidenceLog:
        assert_actor_cannot_write(self.evidence_root, self.runtime_root)
        return EvidenceLog(self.evidence_root / "evidence.jsonl")

    def denial_log_path(self, locus_id: str) -> Path:
        return self.evidence_root / "denials" / f"{locus_id}.jsonl"


def count_denials(runtime: Runtime, locus_id: str) -> int:
    path = runtime.denial_log_path(locus_id)
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def build_sandbox(runtime: Runtime, spec: LocusSpec) -> tuple[Path, Mapping[str, Any]]:
    """Create the sandbox, project the window, write the bias and the task."""
    spec.projection.check()

    sandbox = runtime.sandbox_for(spec.locus_id)
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)

    manifest = window_mod.materialize(
        spec.source_root, spec.relpaths, sandbox / WINDOW_DIRNAME
    )

    (sandbox / AGENT_NAME).write_text(
        compile_bias(runtime.world_bias, runtime.class_bias), encoding="utf-8"
    )
    (sandbox / TASK_NAME).write_text(spec.task.rstrip() + "\n", encoding="utf-8")
    return sandbox, manifest


def run_locus(
    runtime: Runtime,
    spec: LocusSpec,
    executor: Executor,
    state: State,
    *,
    prompt: str | None = None,
    denial_limit: int | None = None,
) -> LocusResult:
    """Project, execute, parse, ground, admit -- and log every step.

    Admission happens here, when the branch closes. A fold downstream reads
    these entries; it must never admit them a second time.

    A locus that exceeded `denial_limit` closes with nothing admitted. It was
    terminated, and a terminated locus contributes no knowledge -- otherwise
    boundary probing is free: probe until you are cut off, and keep whatever
    you managed to say on the way out.
    """
    evidence = runtime.evidence_log()
    sandbox, manifest = build_sandbox(runtime, spec)
    window_dir = sandbox / WINDOW_DIRNAME

    evidence.append(
        "projection",
        locus_id=spec.locus_id,
        window_id=manifest["window_id"],
        sources=[entry["relpath"] for entry in window_mod.sources(manifest)],
        withheld=list(spec.projection.withheld),
    )

    raw = executor.run(sandbox, prompt or spec.task, locus_id=spec.locus_id)
    result_path = sandbox / RESULT_NAME
    if not result_path.is_file():
        result_path.write_text(raw if isinstance(raw, str) else str(raw), encoding="utf-8")

    denials = count_denials(runtime, spec.locus_id)
    terminated: str | None = None
    if denial_limit is not None and denials > denial_limit:
        terminated = (
            f"{denials} read denials exceeds the limit of {denial_limit}; "
            "the locus was terminated and admits nothing"
        )
        evidence.append("termination", locus_id=spec.locus_id, reason=terminated, denials=denials)

    try:
        outcome = parse_outcome(raw)
    except ParseError as exc:
        # Never a partial Answer. The scheduler turns this into an Escalation.
        evidence.append("parse_failure", locus_id=spec.locus_id, error=str(exc))
        return LocusResult(
            locus_id=spec.locus_id,
            sandbox=sandbox,
            window_dir=window_dir,
            manifest=manifest,
            outcome=None,
            parse_error=str(exc),
            denials=denials,
            terminated=terminated,
        )

    evidence.append(
        "outcome",
        locus_id=spec.locus_id,
        kind=kind_of(outcome),
        window_id=manifest["window_id"],
    )

    grounded: list[GroundedClaim] = []
    entry_ids: list[str] = []
    if isinstance(outcome, Answer) and terminated is None:
        for index, claim in enumerate(outcome.claims):
            result = ground_mod.ground_claim(claim, window_dir, manifest)
            grounded.append(result)
            evidence.append(
                "grounding",
                locus_id=spec.locus_id,
                claim=result.as_dict(),
            )
            entry_ids.append(
                state.admit(
                    spec.locus_id,
                    result,
                    window_id=manifest["window_id"],
                    index=index,
                )
            )

    return LocusResult(
        locus_id=spec.locus_id,
        sandbox=sandbox,
        window_dir=window_dir,
        manifest=manifest,
        outcome=outcome,
        grounded=tuple(grounded),
        entry_ids=tuple(entry_ids),
        denials=denials,
        terminated=terminated,
    )
