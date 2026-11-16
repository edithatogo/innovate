# V02 benchmark review lane

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-v02-benchmark-review/innovate`.
- Branch: `codex/innovate-v02-benchmark-review`; base `57d2916586d107c8affe90355e453abe27f01c26`.
- Bounded issue: reject invalid temporal splits and prevent non-finite or failed predictions being reported as successful. Allowed files: this lane handoff, `validation/benchmarks/protocol.py` and `tests/validation/test_temporal_benchmark.py`.
- No external or native object scope. Shared track plans, registries and CI remain with their existing integrator.
- Next operation: hand off this reviewed scoped commit for integration and the remaining V02 work; do not mark V02 or the empirical track complete.

## Finding and correction

At the base revision, `validate_split` accepted negative training indices and
an out-of-range holdout. A predictor returning NaN produced status `ok` with a
NaN RMSE. The implementation also silently shortened a declared horizon when
insufficient observations were present.

The bounded correction validates origin, complete horizon, index types,
bounds, ordering and uniqueness. It rejects non-finite observed training or
holdout values before prediction. Missing, malformed, non-finite or numerically
unscorable predictions and predictor exceptions now return explicit `failed`
results with the seed; exception results retain the exception type without its
message. The run reads only its training and declared holdout window, so an
unobserved later value does not affect that run. These checks retain the
existing scoring operation; they do not create a new scientific model or claim
that a source vintage, protocol or prediction has been scientifically qualified.

## Evidence and review

- The initial focused run failed because the original implementation accepted
  a negative training index. This was the red state.
- Repo-local `.venv/bin/python` reported CPython 3.15.2. pytest 9.2.0 and Ruff
  0.17.5 were installed under constraints exported from the unchanged lock.
- `uv run --locked --no-sync --python .venv/bin/python pytest tests/validation/test_temporal_benchmark.py -q`:
  **30 passed** on macOS arm64. The successful synthetic case checks an
  independently calculated RMSE and the exact predictor inputs. Negative cases
  cover negative, duplicate, unordered, out-of-bounds and wrongly typed
  indices; incomplete horizons; non-finite observations and predictions;
  numerical overflow; wrong prediction length; and predictor exceptions.
- Ruff format and lint checks passed for both changed Python files.
  `.venv/bin/python scripts/check_repository_policy.py` passed locally; live
  settings were not checked. `git diff --check` passed.
- Reviewed SHA-256: protocol
  `21d8396c039d54fb857d241178ed2fba53c9c818aff4f9f3d869b91a8b9c2e6c`;
  tests `8d81482da091f9456f086b1fe481c78eeb63236e6b2df797db115aecf3455a83`.

## Remaining gates

V02 remains incomplete. This increment does not establish as-of source-vintage
integrity, frozen tuning/baseline budgets, probabilistic scores, calibration,
memory measurement or aggregated failure denominators. Its V01 prerequisite
and the other empirical-track review findings remain open. The integrator owns
correction of the shared plan and registry's unsupported completion marks and
must add the affected offline test selector to shared CI. No hosted run,
scientific acceptance, release or archive is claimed.
