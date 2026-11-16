# Frontier repeat-use input and overflow correction

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-frontier-demand-fix/innovate`.
- Branch: `codex/innovate-frontier-demand-guard`; base
  `621613d8e7189d26b528c0c7a4e04656dde3ae02`.
- Bounded issue: A05 repeat-use operations can accept invalid accumulated
  stocks or active stocks and return non-finite output after finite arithmetic
  overflows. Reject invalid consumed inputs and unrepresentable results while
  retaining the existing balance and negative-stock contract.
- Allowed files: `rust/crates/innovate-core/src/models/repeat_use.rs`,
  `rust/crates/innovate-core/tests/repeat_use_balance.rs`, and this handoff.
  This lane does not own shared manifests, plans, providers or promotion.
- PR #671 at `070a04424dfb084758d1c0b201bf2980002ea81d` edits comments in
  the same source file and describes the current lack of active-stock
  validation. The integrator must preflight and reconcile that description
  with any accepted correction; neither lane may overwrite the other.
- Native scope: local Rust repeat-use calculations and focused regressions.
- The unchanged implementation failed 4 of 6 tests: it accepted negative
  accumulated flows and negative active stock, returned infinite stock after
  overflow, and changed a stock from 1 to 0 at zero elapsed time. The correction
  validates consumed stock/flow inputs, returns `non_finite_result` for
  unrepresentable positive-time outputs, and preserves the exact state at zero
  time after validating inputs. Existing negative-stock handling remains.
- With Rust `1.99.1`, repo-local Python `3.15.2` and root `Cargo.lock` SHA-256
  `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`,
  `cargo test --locked -p innovate-core --test repeat_use_balance -j 2` passed
  all 6 tests. `cargo test --locked -p innovate-core --test public_contract_edges
  lag_and_active_use_fail_closed_on_invalid_inputs -j 2` passed 1 selected test
  (4 filtered). Rustfmt, `git diff --check`, and the dependency-free repository
  policy check passed; live settings were not checked.
- Logs are `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/` followed by
  `frontier-repeat-red.log`, `frontier-repeat-green.log` and
  `frontier-repeat-contract.log`. Source SHA-256 values: repeat-use module
  `1e577c1236ba1aad1cff5f25dcbc0e0e439f1df286b1ff451d20a69d64c1e5b0`;
  test target `e8ec3b14136736d5dbd5197d25da10c065f686a16cc630c60d51c651da700207`.
- Review found no unresolved issue in this bounded correction. The added
  non-medical steady-state and zero-transaction fixture is not full A05
  scientific acceptance. Provider, installed-consumer, hosted CI and release
  gates remain separate.

## Terminal handoff for the Frontier correction lane

- Source commits are `621613d8e7189d26b528c0c7a4e04656dde3ae02` (demand)
  and `f0209a6c` (repeat use). The first slice's detailed evidence is in
  [demand-guard-lane-20261116.md](demand-guard-lane-20261116.md).
- At source HEAD `f0209a6c`, the combined command `cargo test --locked -p
  innovate-core --test competition_conservation --test repeat_use_balance
  --test public_contract_edges -j 2` passed all 15 tests with none ignored or
  filtered. The full log is
  `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/frontier-final-tests.log`.
  Rustfmt, repository policy, Conductor link hygiene and `git diff --check`
  also passed at that source HEAD. These are local checks, not hosted CI or
  full scientific qualification.
- Frontier A07/A08 and G01-G04 and ecosystem E02/E04 remain incomplete.
  Paignia PR #27 was open with checks queued at
  `6f27257400fb25f44603883615f30447fbc5d4e4`; Voiage PR #1340 was open at
  `a9869ced3e676178daafa8815ccf80e3e6d50b28` with checks still pending. Their
  owners retain those changes and any shared pin or lock promotion.
- The integrator's next operation is an exact-range read-only integration
  preflight, including PR #671's same-file edits, followed by semantic
  reconciliation of its active-stock documentation and the focused tests on
  the integrated source. The existing games lock mismatch, provider-version
  identity finding and pending external acceptance remain open. No track
  completion or release is claimed by this handoff.
