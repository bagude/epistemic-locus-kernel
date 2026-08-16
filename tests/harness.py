"""A twenty-line test runner.

These suites are plain scripts, not pytest, and they must run with zero
installed packages. That constraint is not stylistic: the kernel's whole claim
is that its invariants hold without anything you have to trust and install, and
a test suite that needs a package to prove it undercuts the claim slightly.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Failure(AssertionError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise Failure(message)


def equal(actual, expected, message: str = "") -> None:
    if actual != expected:
        raise Failure(f"{message or 'values differ'}\n  expected: {expected!r}\n  actual:   {actual!r}")


def raises(exception_type, callable_, message: str = ""):
    try:
        callable_()
    except exception_type as exc:
        return exc
    except Exception as exc:  # noqa: BLE001 - the wrong exception is a failure
        raise Failure(
            f"{message or 'wrong exception'}: expected {exception_type.__name__}, "
            f"got {type(exc).__name__}: {exc}"
        ) from exc
    raise Failure(f"{message or 'no exception'}: expected {exception_type.__name__}, nothing raised")


def run(namespace: dict, title: str) -> int:
    tests = sorted(
        (name, fn)
        for name, fn in namespace.items()
        if name.startswith("test_") and callable(fn)
    )
    failures: list[tuple[str, str]] = []

    for name, fn in tests:
        try:
            fn()
            print(f"  ok   {name}")
        except Exception:  # noqa: BLE001 - report and continue
            print(f"  FAIL {name}")
            failures.append((name, traceback.format_exc()))

    print(f"\n{title}: {len(tests) - len(failures)}/{len(tests)} passing")
    for name, trace in failures:
        print(f"\n--- {name} " + "-" * (60 - len(name)))
        print(trace)
    return 1 if failures else 0


# --------------------------------------------------------------------------
# a repository, a runtime, and an evidence root outside it
# --------------------------------------------------------------------------

import tempfile  # noqa: E402
from kernel.locus import LocusSpec, Runtime  # noqa: E402
from kernel.state import State  # noqa: E402

WORLD_BIAS = "You are part of an inquiry into a repository."
CLASS_BIAS = "Your window is the world. Cite by source_id."

#: A four-file repository. Exactly one path writes a customer e-mail to the
#: log, and it is the one a badly-windowed inquiry never sees.
DEFAULT_FILES = {
    "auth/login.py": "def login(user):\n    log.info('login attempt')\n    return True\n",
    "billing/invoice.py": "def send(user):\n    log.info(f'invoice for {user.email}')\n",
    "common/util.py": "def redact(value):\n    return '***'\n",
    "common/config.py": "LOG_LEVEL = 'INFO'\nREDACT_PII = True\n",
}


class Fixture:
    def __init__(self, stack, files: dict) -> None:
        self.base = Path(stack.name)
        self.source_root = self.base / "repo"
        self.runtime_root = self.base / "runtime"
        self.evidence_root = self.base / "evidence"
        for relpath, body in files.items():
            path = self.source_root / relpath
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        self.runtime = Runtime(
            runtime_root=self.runtime_root,
            evidence_root=self.evidence_root,
            world_bias=WORLD_BIAS,
            class_bias=CLASS_BIAS,
        )
        self.state = State(self.evidence_root / "state.jsonl")

    def write(self, relpath: str, body: str) -> None:
        (self.source_root / relpath).write_text(body, encoding="utf-8")

    def spec(self, locus_id: str, relpaths, task: str = "does the log leak e-mail?") -> LocusSpec:
        return LocusSpec(
            locus_id=locus_id,
            task=task,
            source_root=self.source_root,
            relpaths=tuple(relpaths),
        )


def fixture(files: dict | None = None):
    """Returns `(context_manager, Fixture)`. Use as `stack, fx = fixture()`."""
    stack = tempfile.TemporaryDirectory()
    return stack, Fixture(stack, files if files is not None else dict(DEFAULT_FILES))
