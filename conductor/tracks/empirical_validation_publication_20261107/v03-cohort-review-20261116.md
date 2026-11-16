# V03 cohort review lane

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-v03-cohort-review/innovate`.
- Branch: `codex/innovate-v03-cohort-review`; base `57d2916586d107c8affe90355e453abe27f01c26`.
- Bounded issue: prevent self-declared cohort labels from being treated as qualified cross-domain validation. Allowed files: this lane handoff and `tests/validation/test_cross_domain_protocol.py`.
- No native or external object scope. Shared cohort protocols, source/receipt schemas, track plans, registry and CI remain with their existing integrator.
- Next operation: hand off this reviewed test correction for integration and the still-open source and comparative qualification; do not mark V03 complete.

## Finding and bounded correction

At the base revision the cross-domain test checked three self-declared labels,
while the shared plan marked V03 complete. The checked-in protocol does not
bind source revisions, rights instruments, coverage, observed grain, frozen
splits or comparative results. Its licence and observation labels therefore
remain unverified declarations, not source qualification.

The test-owned guard now rejects duplicate/malformed cohort identities,
unknown observation kinds, non-boolean relabelling flags and relabelling a
non-adoption measure as new adopters. It explicitly reports each present cohort
and the comparative evaluation as unqualified. Self-declared extra metadata
cannot make the check pass. This is an interim fail-closed guard; it does not
invent a shared source/receipt schema or establish rights or data semantics.

## Evidence and review

- The initial focused test failed because the scaffold returned no qualification
  errors for self-declared labels. This was the red state.
- Repo-local `.venv/bin/python` reported CPython 3.15.2. pytest 9.2.0 and Ruff
  0.17.5 were installed under constraints exported from the unchanged lock.
- `uv run --locked --no-sync --python .venv/bin/python pytest tests/validation/test_cross_domain_protocol.py -q`:
  **9 passed** on macOS arm64. Cases cover unqualified self-declarations,
  duplicate/missing cohorts, unknown observation kinds, invalid flag types,
  and five non-adoption measure types that must not be relabelled.
- Ruff format and lint checks passed for the changed test file.
  `.venv/bin/python scripts/check_repository_policy.py` passed locally; live
  settings were not checked. `git diff --check` passed.
- Reviewed SHA-256 for `tests/validation/test_cross_domain_protocol.py`:
  `61620ac1f9776be7701cd28fd9ae341234f9a10793a3e422344df50c81424e34`.

V03 remains incomplete. The integrator must correct its unsupported shared
completion mark; the source owners and scientific lane must establish exact
source identity, rights, coverage and observation meaning, then freeze and run
the required native/reference comparisons and preserve failures and negative
results. No real cohort, hosted CI, scientific acceptance, release or archive
is claimed by this increment.
