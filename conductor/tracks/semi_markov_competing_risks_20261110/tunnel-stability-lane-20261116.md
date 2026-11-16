# Semi-Markov tunnel numerical stability

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-semi-markov-stability/innovate`.
- Branch: `codex/innovate-semi-markov-stability`; base
  `b29a1d27f54fdd08d77881ee999772fceab7c03a`.
- Bounded issue: the existing SM02 tunnel calculation loses very small relapse
  probabilities through cancellation and can return non-finite hazards or
  cohort totals for finite inputs. Reproduce and correct those cases while
  preserving the one-step hazard and terminal-bin semantics.
- Allowed files: `rust/crates/innovate-core/src/models/semi_markov.rs`,
  `rust/crates/innovate-core/tests/semi_markov_kernels.rs`, and this handoff.
  Shared plans, registries, dependency pins, tabular schemas, tobac files and
  promotion remain outside this packet.
- Innovate PR #671 at `070a04424dfb084758d1c0b201bf2980002ea81d` edits
  documentation in the same Rust source file. The integrator must preflight and
  preserve both lanes. The active tobac merge owner retains its worktree and
  current operation.
- Native scope: local Rust tunnel-state computation and focused regressions.

## Red/green evidence and review

- With the new tests and unchanged source, `cargo test --locked -p
  innovate-core --test semi_markov_kernels -j 2` returned 5 passed and 4 failed:
  tiny positive relapse became zero, an overflowing hazard returned infinity,
  overflowing cohort totals returned infinity, and `usize::MAX` tunnel length
  panicked. The independent small-hazard fixture has expected flows 0.1 and
  0.0001; a separate `ln(2)` fixture expects half the cohort to exit.
- The correction evaluates `1 - exp(-hazard)` using `exp_m1`, rejects a
  non-finite computed hazard or cohort accumulation, and checks the tunnel
  length before adding one. Existing terminal-bin and parameter checks remain.
- `cargo test --locked -p innovate-core --test semi_markov_kernels --test
  inference_failure_contracts -j 2` passed all 12 tests (9 + 3), with none
  ignored or filtered. Rustfmt, `git diff --check`, repository policy and
  Conductor registry-link hygiene passed within their reported scopes.
- Actual Rust/Cargo `1.99.1`, repo-local Python `3.15.2`; root Cargo.lock
  SHA-256 `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
  Source SHA-256:
  `45ef6b3f5c93c21755136f4d19d3ff33f4ec39137374cc3a89e6d7dfc524cd58`;
  test SHA-256:
  `8061b21c1dcc96da65ad64c8ed92e2fd4693de8d1da444a2007f548be6b0c2c6`.
  Red and green logs are `semi-markov-red.log` and `semi-markov-green.log` in
  `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/`.
- Review found no remaining defect in this bounded numerical correction.
  The current Python native module does not expose these SM01/SM02 or SM03
  entrypoints, and tobac parity is not established by these Rust tests. The
  existing integrator retains shared interfaces, plan status and promotion.
