# Plan

- [x] Reconcile issue, main, open PRs, current native architecture and CI ownership.
- [x] Implement isolated serial profiles and regression tests for invalidation,
  concurrency, real test accounting and fail-closed results.
- [x] Trial bounded migration-policy mutation with normal imports; retain all outcomes.
- [x] Measure baseline/cold/warm/changed testmon runs and ctrace/sysmon parity.
- [x] Document applicability, exclusions, reproduction commands and limitations.
- [x] Run independent review and ordinary verification. Fix interrupted process
  cleanup, stale success stamps, skip-only results and Gremlins report isolation.
- [!] Local full native build: both locked release and reduced-memory dev builds
  were killed with SIGKILL. Do not claim complete native or clean-package execution.
- [~] Prepare focused PR and inspect exact-head hosted gates before integration.

All broader scientific/release gates remain open. This track does not authorize
changes to other active tracks or adoption of an unqualified native runtime.

See [qualification.md](qualification.md) and [evidence.json](evidence.json) for
commands, source hashes, actual counts, timing samples and remaining gates.

## PR #741 optional Coverage qualification — 17 December 2026

Bounded follow-up at `89997ca0918f4c2c9fe768af25e2792c8eaf20cd`: align the
optional input pin and runtime version guard with the generated requirements'
Coverage 7.18.0 pin. Production dependencies and ordinary CI selection remain
unchanged. Historical qualification records retain their original versions.

An owned repo-local CPython 3.15.2 environment ran `uv pip compile` with
`--universal --generate-hashes` and installed the result with `--require-hashes`.
The current PR's generated requirements already select the same nine package
versions, including Coverage 7.18.0; its lock bytes are retained without manual
editing. The regenerated local file's command header used `.venv-native/bin/python`.

All 137 focused migration/profile tests passed, including the real testmon
selection, changed-source failure and cache-recovery integration test. Actual
`coverage-ctrace` and `coverage-sysmon` profiles each executed 88 policy tests,
with zero skips and failures. Both measured 91/92 statements and 57/58 branches
and produced the same measurement digest:
`d5eb5e1354021f9be1886e091356d05c7e448e03c452e584936b82d7728c1670`.

Commands: `uv pip compile scripts/test_acceleration/requirements.in --python
.venv-native/bin/python --universal --generate-hashes --output-file
scripts/test_acceleration/requirements.txt`; `uv pip install --python
.venv-native/bin/python --require-hashes -r scripts/test_acceleration/requirements.txt`;
`.venv-native/bin/python -m pytest tests/native/test_migration_policy.py
tests/native/test_migration_mutation.py tests/native/test_test_acceleration.py
tests/native/test_test_acceleration_metrics.py tests/native/test_test_acceleration_process.py
tests/test_acceleration/test_testmon_integration.py -q`; and
`.venv-native/bin/python -m scripts.test_acceleration coverage-ctrace --scope policy
--timeout 60`, repeated with `coverage-sysmon`.

These are local tooling results. Native scientific/platform acceptance, all
38 migration obligations and release gates are unchanged. Required hosted checks
must qualify the published repair commit before integration.
