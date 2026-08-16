# Epistemic Locus Kernel — working brief

A read-only sandbox for LLM loci. The model is generative; binding authority
lives in the harness. Stdlib only, no network, Python 3.12.

Two senses of "onboarding" collide in this repo and it matters which you are
in. **This file is the bias for a session developing the kernel.** The bias
for a locus *running under* the kernel is `.claude/agents/reader.md`, and it
is compiled into `agent.md` at spawn. Neither file ever contains a task.

```bash
python3 tests/test_kernel.py        # 19 — window, hook, grounding, state, scheduler
python3 tests/test_fold.py          #  8 — composition
python3 examples/pii_audit/run.py   # end-to-end worked example, offline
```

Both suites are plain scripts, not pytest. Keep them that way: they must run
with zero installed packages.

## Non-negotiable

These are the point of the project. If a change requires weakening one, that
is the finding — say so, don't route around it.

1. **Verdicts are machine-issued.** A model proposes predicates; `ground.py`
   evaluates them. There is no code path where model output becomes a
   grounding verdict. `Error` is never a soft pass.
2. **No self-reported confidence.** `parse_outcome` rejects
   `confidence|certainty|score|probability` as a *field name* at any depth of a
   result body. `Answer` has no slot for it. This is deliberate and not an
   ergonomics problem. Prose in a value is not policed — policing prose is not
   a mechanism, and a hedge in prose is not a slot.
3. **Not-knowing is a peer of knowing.** All six outcome kinds close a locus
   successfully. `InsufficientWindow` must never become a retry that costs the
   locus anything — it propagates to `Unanswerable` at the scheduler.
4. **Reads resolve before they are checked.** Every containment test runs
   `realpath` first. Materialization refuses symlinked sources; the hook
   re-checks anyway. Do not optimise one of those away.
5. **Windows are frozen.** Projection is a copy. A live source edit shows up as
   drift, never as a rewritten past window.
6. **Negatives are scoped and scanned.** Absence claims carry a regex and the
   whole window is scanned. Patternless absence is `nonbinding` — unfalsifiable
   is not a verdict. Unions go over the union of member windows, never wider.
7. **The scheduler is not a model.** Selection is a verdict. `Policy` is a
   frozen dataclass of numbers, and `decide_expansion` is a free function so
   the policy can be evaluated without a runtime or an executor. A policy you
   cannot exercise in isolation is a policy nobody can audit.
8. **`Answer` is inadmissible at a fold.** Only `Contradiction`, `Ambiguity`,
   `PredicateProposal`. A composer that can only compose is an averager.

**If a test fails because a rule got stricter, update the test.** That already
happened twice. `test_absence_is_scoped_not_global` broke when patternless
absence became non-binding, and the test was tightened rather than the rule
relaxed. `test_denial_pattern_terminates_and_escalates` broke because a locus
terminated for boundary probing still had its claims admitted — the rule got a
`denial_limit` on `run_locus` rather than the test getting an exemption.

## Map

```
kernel/types.py      sum-type outcomes, parser, the confidence rejection
kernel/paths.py      realpath containment, symlink detection
kernel/window.py     materialize / manifest / verify_projection / drifted_sources
kernel/evidence.py   append-only JSONL, hash chain, assert_actor_cannot_write
kernel/ground.py     predicate allowlist, scan_window, claim grounding
kernel/state.py      fold of an append-only log; retraction; staleness
kernel/locus.py      bias compilation, Projection legality, executors
kernel/scheduler.py  fixed policy, Unanswerable, Escalation
kernel/fold.py       branch collection, sha conflicts, absence union, residue
hooks/read_guard.py  PreToolUse deny-by-default outside window/**
bin/kernel.py        pursue / state / verify
```

## Traps this repo has already fallen into

- **Double admission.** `run_locus` admits Answer claims when a branch closes.
  `mechanical_fold` must never re-admit them — it only invalidates. Covered by
  `test_fold_does_not_readmit_branch_claims`, which also asserts the string
  `state.admit(` does not appear in `kernel/fold.py`.
- **Detection without propagation.** Divergent sha was found and nothing marked
  the dependents stale. `mark_stale` existing is not the same as it being
  called. Covered by `test_divergent_sha_is_detected_and_stales_dependents`.
- **Absence needs the whole window as its dependency.** `run_locus` records
  every source id in the window for absence claims, not the (empty) cited set,
  or drift can never invalidate a negative.
- **Fold windows must include `window.json`, not just `result.json`.** Without
  the manifests the fold cannot see that W_A ≠ W_B. `collect_branches` raises
  rather than degrading.
- **`S1` is not a global name.** It is the first source of *some* window, and
  two branches given different files both call theirs `S1`. State dependencies
  are stored as `<locus_id>:<source_id>` (`kernel.state.qualify`); unqualified
  ids make a fold stale the wrong branch's claims.
- **Termination has to precede admission.** A locus cut off for boundary
  probing whose claims were already admitted makes probing free: probe until
  you are stopped, keep whatever you said on the way out. `run_locus` takes a
  `denial_limit` and admits nothing when it is exceeded.
- **Invalidation outranks staleness.** The divergence check stales entries
  before the absence check runs, so the absence check considers `stale` as
  well as `binding` entries. Knowing a claim is false is strictly more than
  knowing it needs re-checking, and `State.entries` resolves the overrides in
  that order.
- **Staleness follows dependency edges, not loci.** A cited claim naming only
  `auth/login.py` survives drift in `common/redact.py` even though the same
  locus made both claims. Staling the whole locus is cheap and makes drift
  anywhere look like drift everywhere.

## Unverified surface

`ClaudeCodeExecutor.settings`, `argv`, the ambient-suppression env vars, and
the hook's stdin schema are all Claude Code interface, not ours. That knowledge
is confined to `ClaudeCodeExecutor` and `read_guard.extract` on purpose.
`resolve_target` and `decide` are tested independently so they survive schema
drift. Verify against the installed version before trusting a live run; report
a mismatch rather than guessing a flag name. A wrong flag that is silently
ignored produces a locus with no read guard, which looks exactly like a locus
that behaved.

## Do not

- Add `Bash`, `Write`, `Edit`, Web, MCP or DB access to the read-only locus
  class. A **write** channel is the larger change: the hook config, the
  projection and the hashed artifacts are unreachable today only because no
  write tool exists. The containment argument has to be rebuilt, not extended.
- Put a model anywhere in `scheduler.py` or in the mechanical half of
  `fold.py`.
- Add a dependency. If something needs numpy, it probably belongs in a
  predicate evaluated outside the kernel.
- Widen a rule to make a test pass.

## Open

Nothing decides *when* a stale entry gets re-verified. The state knows which
claims need re-checking and will not act on it — `bin/kernel.py state` prints
the fact rather than hiding it. That is the next scheduler policy and it is a
policy question, not a mechanism one.
