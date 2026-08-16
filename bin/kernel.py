#!/usr/bin/env python3
"""`pursue` / `state` / `verify`.

    python3 bin/kernel.py pursue  --task "..." --source-root . --sources a.py b.py
    python3 bin/kernel.py state   --evidence runtime/evidence
    python3 bin/kernel.py verify  --evidence runtime/evidence --window runtime/loci/L/sandbox/window

`pursue` runs a real locus, which means a real executor. `ClaudeCodeExecutor`
is unverified interface surface -- see its docstring -- so `--scripted` exists
to drive the whole pipeline from a JSON file of canned results, which is how
the tests and the worked example exercise every invariant offline.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kernel import window as window_mod  # noqa: E402
from kernel.evidence import EvidenceError, EvidenceLog  # noqa: E402
from kernel.locus import (  # noqa: E402
    ClaudeCodeExecutor,
    LocusSpec,
    Runtime,
    ScriptedExecutor,
)
from kernel.scheduler import Escalation, Policy, Scheduler, Unanswerable  # noqa: E402
from kernel.state import State  # noqa: E402

DEFAULT_CLASS_BIAS = ROOT / ".claude" / "agents" / "reader.md"


def _runtime(args) -> Runtime:
    class_bias = Path(args.class_bias) if args.class_bias else DEFAULT_CLASS_BIAS
    return Runtime(
        runtime_root=Path(args.runtime),
        evidence_root=Path(args.evidence),
        world_bias=Path(args.world_bias).read_text(encoding="utf-8") if args.world_bias else "",
        class_bias=class_bias.read_text(encoding="utf-8") if class_bias.is_file() else "",
    )


def cmd_pursue(args) -> int:
    runtime = _runtime(args)
    state = State(Path(args.evidence) / "state.jsonl")
    policy = Policy(
        max_expansions=args.max_expansions,
        max_denials_per_locus=args.max_denials,
        expansion_prefixes=tuple(args.expansion_prefix or ()),
    )

    if args.scripted:
        executor = ScriptedExecutor(json.loads(Path(args.scripted).read_text(encoding="utf-8")))
    else:
        executor = ClaudeCodeExecutor(hook_path=ROOT / "hooks" / "read_guard.py", model=args.model)

    spec = LocusSpec(
        locus_id=args.locus_id,
        task=args.task,
        source_root=Path(args.source_root),
        relpaths=tuple(args.sources),
    )
    resolution = Scheduler(runtime, state, policy).pursue(spec, executor)

    print(f"resolution: {resolution.kind}")
    for locus in resolution.loci:
        window = ", ".join(window_mod.relpaths(locus.manifest))
        print(f"  {locus.locus_id:<14} {locus.kind or 'PARSE_FAILURE':<20} [{window}]")
        if locus.terminated:
            print(f"    terminated: {locus.terminated}")

    if isinstance(resolution.result, (Unanswerable, Escalation)):
        print(json.dumps(resolution.result.as_dict(), indent=2))
        # Neither is a crash and neither is an answer. Exit 3 so a caller can
        # route it to a human without confusing it with a failed run.
        return 3

    for entry in state.binding():
        print(f"  binding  {entry.entry_id:<14} {entry.statement}")
    return 0


def cmd_state(args) -> int:
    state = State(Path(args.evidence) / "state.jsonl")
    entries = state.entries()
    if not entries:
        print("no state entries")
        return 0
    width = max(len(entry.entry_id) for entry in entries)
    for entry in entries:
        print(f"{entry.status:<10} {entry.entry_id:<{width}} {entry.kind:<16} {entry.statement}")
    print(
        f"\n{len(state.binding())} binding, {len(state.stale())} stale, "
        f"{len(entries)} total"
    )
    if state.stale():
        # The open question, stated where someone will read it: the state knows
        # which claims need re-checking and nothing decides when that happens.
        print("stale entries are not scheduled for re-verification by any policy that exists yet")
    return 0


def cmd_verify(args) -> int:
    failures = 0

    for name in ("evidence.jsonl", "state.jsonl"):
        path = Path(args.evidence) / name
        if not path.is_file():
            continue
        log = EvidenceLog(path)
        try:
            log.verify_chain()
            print(f"ok    {name}: {len(log.records())} records, chain intact")
        except EvidenceError as exc:
            print(f"FAIL  {name}: {exc}")
            failures += 1

    if args.window:
        divergences = window_mod.verify_projection(args.window)
        if divergences:
            failures += 1
            print(f"FAIL  projection: {len(divergences)} source(s) no longer match the manifest")
            for record in divergences:
                print(f"        {record['relpath']} {record['state']}")
        else:
            print("ok    projection: every frozen copy still matches the manifest")

        drift = window_mod.drifted_sources(args.window, args.source_root)
        # Drift is not a failure. It is the world moving on, and the correct
        # response is re-verification, not an error exit.
        if drift:
            print(f"drift {len(drift)} source(s) changed since the window was frozen")
            for record in drift:
                print(f"        {record['relpath']} {record['state']}")
        else:
            print("ok    no drift: live sources still match the frozen window")

    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kernel", description=__doc__.split("\n")[0])
    parser.add_argument("--runtime", default="runtime", help="where sandboxes live")
    parser.add_argument(
        "--evidence",
        default="runtime-evidence",
        help="where the trail lives; must resolve outside --runtime",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pursue = sub.add_parser("pursue", help="run a locus under fixed policy")
    pursue.add_argument("--task", required=True)
    pursue.add_argument("--source-root", required=True)
    pursue.add_argument("--sources", nargs="+", required=True, help="root-relative paths")
    pursue.add_argument("--locus-id", default="L_0")
    pursue.add_argument("--world-bias", help="path to the world bias file")
    pursue.add_argument("--class-bias", help=f"defaults to {DEFAULT_CLASS_BIAS}")
    pursue.add_argument("--scripted", help="JSON file of canned results, for offline runs")
    pursue.add_argument("--model")
    pursue.add_argument("--max-expansions", type=int, default=Policy.max_expansions)
    pursue.add_argument("--max-denials", type=int, default=Policy.max_denials_per_locus)
    pursue.add_argument("--expansion-prefix", action="append")
    pursue.set_defaults(func=cmd_pursue)

    state = sub.add_parser("state", help="fold the claim log and print it")
    state.set_defaults(func=cmd_state)

    verify = sub.add_parser("verify", help="check the trail, the projection and drift")
    verify.add_argument("--window", help="a window directory to verify")
    verify.add_argument("--source-root", help="override the manifest's recorded source root")
    verify.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
