# V04 performance receipt review lane

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-v04-performance-review/innovate`.
- Branch: `codex/innovate-v04-performance-review`; base `57d2916586d107c8affe90355e453abe27f01c26`.
- Bounded issue: prevent the existing performance receipt check from accepting fabricated or incomparable metadata. Allowed files: this lane handoff and `tests/validation/test_performance_receipts.py`.
- No native or external object scope. Shared performance protocols, receipt schemas, track plans, registries and CI remain with their existing integrator.
- Next operation: hand off this reviewed test correction for integration and the still-open native/comparative qualification; do not mark V04 complete.

## Finding and bounded correction

At the base revision, a positive self-reported elapsed time and a negative or
NaN absolute error could pass `validate_performance_receipt`. The checker also
compared an absolute error to the protocol's relative-error tolerance. A
plausible timing number alone does not establish a native run or equivalent
workloads.

The test-owned checker now validates workload identity, positive integer timing,
finite nonnegative absolute and relative errors, and the declared relative
threshold without comparing it to an absolute error. It reports all current
metadata-only receipts as unqualified because no source-bound execution and
comparable-workload receipt has been qualified in this lane. The existing
native benchmark test remains available and would test an actual command, but
its result is not treated as comparative performance acceptance.

The current Bass benchmark compares `predict_classical` through
`bass::evaluate` with `bass_cumulative`, which is the same underlying kernel.
That check is not an independent accuracy oracle. Cold/warm timing, compilation
and transfer, peak memory, hardware identity and comparable baselines remain
unestablished.

## Evidence and review

- The initial focused test failed because a receipt with `max_abs_error=-1`
  returned no errors. This was the red state.
- Repo-local `.venv/bin/python` reported CPython 3.15.2. pytest 9.2.0 and Ruff
  0.17.5 were installed under constraints exported from the unchanged lock.
- The six explicitly selected offline receipt-check tests (including their
  parameter cases) reported **15 passed** on macOS arm64. They exercise
  negative, non-finite and boolean error values; invalid time types/values;
  fabricated metadata; workload mismatch; and distinct absolute and relative
  accuracy criteria. The separate native benchmark test was **not run**.
- Ruff format and lint checks passed with `--no-cache` for the changed file.
  The first format attempt failed because the filesystem was full; the read-only
  no-cache retry passed. Pytest cache remained enabled. The filesystem showed
  approximately 133 MiB available during this checkpoint, so a new native build
  was not started. Rust 1.99.1 is installed via rustup; the default shell Rust
  was 1.100.0 and was not used as evidence.
- `.venv/bin/python scripts/check_repository_policy.py` passed locally; live
  settings were not checked. `git diff --check` passed.
- Reviewed SHA-256 for `tests/validation/test_performance_receipts.py`:
  `1119ae9c3713a60469c35dec02c1af9dcf5fad0a3c66aac92acfaafb7412ef15`.

V04 remains incomplete. The integrator must reconcile the shared completion
marks and qualify a real source-bound performance receipt and independent
accuracy reference. No native benchmark result, full test-suite pass,
scientific acceptance, release or archive is claimed by this increment.
