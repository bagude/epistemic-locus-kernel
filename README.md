# Epistemic Locus Kernel — filesystem harness scaffold

Read-only locus class. The model is generative; binding authority is in the
harness. 27 invariant tests, all passing.

```bash
python3 tests/test_kernel.py        # 19
python3 tests/test_fold.py          #  8
python3 examples/pii_audit/run.py   # worked example, offline and deterministic
```

```
kernel/types.py      sum-type outcomes; Answer has no confidence field
kernel/paths.py      realpath containment; symlink detection
kernel/window.py     materialization (copy, never link), sha256, manifest, drift
kernel/evidence.py   append-only JSONL; hash chain; assert_actor_cannot_write
kernel/ground.py     predicate allowlist evaluated by machine; absence rescoping
kernel/state.py      lineage, retraction, staleness — a fold, not a mutation
kernel/locus.py      bias compilation, projection legality, executors
kernel/scheduler.py  fixed policy; Unanswerable and Escalation as deliverables
kernel/fold.py       branch collection, sha conflicts, absence union, residue
hooks/read_guard.py  PreToolUse deny-by-default outside window/**
bin/kernel.py        pursue / state / verify
```

## What binds

| Property | Mechanism | Test |
|---|---|---|
| Reads confined to `window/**` | hook resolves realpath before containment | `test_hook_blocks_traversal_and_allows_window` |
| Symlinks cannot widen the window | refused at materialization *and* at read | `test_symlinked_source_is_refused`, `test_hook_blocks_symlink_escape_from_inside_window` |
| Past windows are immutable | projection is a copy; live edits show as drift | `test_projection_is_a_copy_and_freezes` |
| A window still matches its own manifest | re-hash on demand; a mismatch is Error, not a pass | `test_tampered_projection_is_detected` |
| Model cannot self-report confidence | parser rejects the field; no Answer slot for it | `test_confidence_is_rejected` |
| Verdicts are machine-issued | predicate allowlist, window-scoped, Error ≠ pass | `test_predicate_error_is_not_a_pass` |
| Negatives never go global | absence rewritten as scoped-to-window | `test_absence_is_scoped_not_global` |
| Audit trail unreachable by actor | evidence root asserted outside sandbox | `test_evidence_outside_sandbox_is_enforced` |
| Tampering with the trail is detectable | each record chains to the digest of the last | `test_evidence_log_is_append_only` |
| Denied expansion reaches the human | `Unanswerable`, not a retry | `test_expansion_budget_yields_unanswerable` |
| Boundary probing terminates | denial count checked *before* admission | `test_denial_pattern_terminates_and_escalates` |
| Bias is static and task-free | `compile_bias` has no task parameter | `test_compiled_bias_carries_no_task` |
| Claims can be withdrawn | append-only retraction + drift-driven staleness | `test_retraction_and_staleness` |

## Design decisions worth arguing with

**The scheduler is not a model.** Selection is a verdict: declining to expand
a branch concludes it was unnecessary. `Policy` is a frozen dataclass of
numbers and prefixes, every decision is logged, and `decide_expansion` is a
free function you can call with three lists and no runtime — a policy that
needs a whole harness to evaluate is one nobody will audit.

**Projections may withhold arguments, not evidence.** `Projection.check`
enforces the allowlist (`reasoning_trace`, `prior_conclusions`,
`author_identity`, `supporting_argument`, `machine_verdict`). Withholding
sources manufactures disagreement that carries no information about the world,
and lets you dial projection entropy arbitrarily high by withholding more.

**Denial patterns terminate.** More than `max_denials_per_locus` read denials
escalates rather than logging, so the permitted region is not searchable by
repeated near-miss probing. A terminated locus admits *nothing* — otherwise
probing is free: probe until you are cut off and keep whatever you managed to
say on the way out.

**Parse failure is never a soft answer.** A malformed result escalates; it does
not degrade into a partial Answer.

**Staleness follows dependency edges, not loci.** A cited claim naming one file
survives drift in another, even when the same locus made both claims. Staling
the whole locus would be cheaper and would make drift anywhere look like drift
everywhere.

## Stubbed / needs your verification

- `ClaudeCodeExecutor.settings`, `argv` and `env` are CLI surface. Verify
  against your installed version — that class is the only place the knowledge
  lives, deliberately. Use `bin/kernel.py pursue --scripted` to drive the whole
  pipeline without it.
- The hook's stdin schema (`tool_name` / `tool_input`) is defensive across
  shapes; `resolve_target` and `decide` are the parts that must be right
  regardless, and both are unit tested directly.
- Ambient suppression is passed as env vars; confirm the real switches.
- Retraction exists; nothing yet decides *when* to re-verify a stale entry.
  `bin/kernel.py state` says so out loud rather than hiding the gap.

## Not claimed

The binding read claim holds for this locus class because its only
information-bearing tools are `Read`, `Glob`, `Grep`, all three gated.

Adding `Bash`, Web, MCP, database or browser access requires each channel to
get its own binding policy. Adding **any write channel** is a different and
larger change: the hook config, the window projection and the hashed artifacts
are unreachable today only because no write tool exists. A write channel puts
the enforcement mechanism inside the actor's reach, and the containment
argument above has to be rebuilt rather than extended.

The evidence chain detects edits, insertions, reordering and truncation. It
does not survive wholesale replacement of the log by a well-formed forgery —
that needs a signature or a second party, and neither is claimed here.

This is a composable boundary primitive, not a sandbox.

## Composition (`kernel/fold.py`)

A fold is a locus whose window is made of other loci's artifacts. Same
`materialize`, same read guard, same sum type — only the source root changes.

```
runtime/folds/F_1/sandbox/window/
    L_a/result.json  L_a/window.json  L_a/window/…
    L_b/result.json  L_b/window.json  L_b/window/…
```

The manifests are projected as **evidence, not argument**. Without them the
fold cannot see that W_A ≠ W_B and will merge two window-scoped negatives into
a repository-wide one. The projected branch windows come too, so that "the
whole window is scanned" is literally true at a fold and not an appeal to what
the branch reported about itself.

Mechanical layer runs first, as a program:

| Check | Rule |
|---|---|
| divergent evidence | same relpath, different sha256 across branches → contradiction, and every dependent state entry goes `stale` |
| absence union | `absence(x,W_A) ∧ absence(x,W_B) ⊢ absence(x, W_A ∪ W_B)` — computed from member window relpaths, so it cannot exceed them by construction |
| absence verification | claims carry a regex; every branch window is re-scanned. Patternless absence is `nonbinding` — it cannot be falsified, so it is not a verdict |
| re-admission | branch claims were admitted when the branch closed; the fold never re-admits, only invalidates |
| non-mechanizable | contributes a non-binding entry, never upgraded by composition |

A branch that is merely *outside* the union is left alone: `L_auth` truthfully
asserting absence over `W_auth` stays true when another branch finds a hit
elsewhere. What is false is the wider claim nobody was entitled to make. A
branch whose own window scans dirty is invalidated — that claim rests on a
window that is not the one projected here.

Only the residue reaches a model, and at a fold `Answer` is not an admissible
return — only `Contradiction`, `Ambiguity`, `PredicateProposal`. Given `Answer`
it would reconcile; the job is to discriminate.

## Worked example

`python3 examples/pii_audit/run.py` — "does any code path write a customer
e-mail to the log without redaction?" over a four-file repo. Three branches
with different windows, a source edit between two spawns, and a fold. The
executor is scripted, so the run is deterministic and nothing in it depends on
a model behaving well.

What the run demonstrates:

- `L_auth` and `L_common` both truthfully assert absence within their own
  windows; the union is still not the repository, and the union is falsified
  by the one window that contains a hit.
- The mid-run edit to `common/redact.py` is caught from the manifests alone —
  no model — and both of `L_auth`'s grounded claims drop out of `binding()`
  into `stale`.
- The fold returns a discriminating question, not a summary.
- An `Answer` submitted at the fold is refused.

Both defects the example originally exposed (duplicate admission; detected
divergence not propagating to staleness) are fixed and now under test in
`tests/test_fold.py`.
