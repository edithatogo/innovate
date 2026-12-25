# V01 oracle review lane

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-v01-oracle-review/innovate`.
- Branch: `codex/innovate-v01-oracle-review`; base `57d2916586d107c8affe90355e453abe27f01c26`.
- Bounded issue: stop the existing test-owned oracle validator from calling unbound or inconsistent reference data qualified. Allowed files: this lane handoff and `tests/validation/test_oracle_manifest.py`.
- No native or external object scope. The shared oracle manifest, input/receipt schemas, track plans, registry and CI remain with their existing integrator.
- Next operation: hand off this reviewed test correction for integration and the still-open independent-oracle qualification; do not mark V01 complete.

## Finding and bounded correction

At the base revision, changing the Bass oracle's input `p` while retaining its
expected value produced no validation errors. The checked-in entries also use
human-readable labels as `implementation_hash` and `kernel_hash`, contain no
bound input digest, and do not establish that the oracle implementation is
independent of the tested kernel.

The test-owned checker now rejects non-SHA-256 hash labels, equal hashes,
invalid tolerances, unsupported sources and inconsistent expected values for
its three narrow analytic cases. It deliberately reports the current registry
as unqualified: even two distinct digest-shaped strings do not themselves bind
an input to an independent source. The shared manifest and source/receipt
schema are unchanged and require integrator qualification.

The tests independently check the exponential Bass `q=0` limit, logistic
midpoint and Norton–Bass pre-launch zero for these existing fixture inputs.
Those checks exercise only the stated analytic identities; they do not execute
or validate the Rust kernels, establish independent package versions, or qualify
substitution/competition models.

## Evidence and review

- The initial focused test failed because the original validator accepted the
  changed Bass input. This was the red state.
- Repo-local `.venv/bin/python` reported CPython 3.15.2. pytest 9.2.0 and Ruff
  0.17.5 were installed under constraints exported from the unchanged lock.
- `uv run --locked --no-sync --python .venv/bin/python pytest tests/validation/test_oracle_manifest.py -q`:
  **11 passed** on macOS arm64. Cases include changed inputs/outputs, malformed
  or equal hashes, missing/invalid source or input and non-positive, boolean or
  non-finite tolerances. Passing tests mean the guard correctly identifies the
  existing registry as incomplete, not that the registry itself is qualified.
- Ruff format and lint checks passed for the changed test file.
  `.venv/bin/python scripts/check_repository_policy.py` passed locally; live
  settings were not checked. `git diff --check` passed.
- Reviewed SHA-256 for `tests/validation/test_oracle_manifest.py`:
  `7daf3793615ce0fa46b3ef01e59e7c0bafd6d2bfcf951f8c1df84f969588e32d`.

V01 and its dependent V02 remain incomplete. The integrator must reconcile
the unsupported shared completion marks, bind actual input and implementation
provenance using an agreed schema, and qualify the required independent model
references. No native run, hosted CI, scientific acceptance, release or
archive is claimed by this increment.
