# Uniformization rare-path review packet

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-semi-markov-stability/innovate`;
  branch `codex/innovate-semi-markov-stability`; base `60610198`.
- Scope: review whether the SM01 Poisson-tail stopping condition prematurely
  returns identity for small positive direct and multi-step transition paths;
  reproduce against independent analytic small-hazard limits and correct the
  bounded numerical defect without changing the public interface or tolerance.
- Allowed paths: `rust/crates/innovate-core/src/models/semi_markov.rs`,
  `rust/crates/innovate-core/tests/semi_markov_kernels.rs`, and this handoff.
  Shared plans, schemas, manifests, integration and promotion remain with the
  existing integrator. PR #671 also edits documentation in the Rust source;
  preflight and preserve both lanes before integrating.

## Review, corrections and evidence

- The unmodified kernel returned identity for both a direct `1e-20`
  transition and a two-step path with leading probability `5e-41`. The first
  focused red run failed both new tests. A first stopping-rule repair passed
  those examples but a separate red case showed that two underflowing shortcuts
  can conceal a representable three-step path; that repair was replaced.
- A 70-state chain then showed that the previous 64-term minimum ceiling could
  omit a representable 69-step contribution. Its focused regression failed
  before extending the term bound to at least the number of states.
- With exit rates `1e-300` and `1e300`, a timestep of `1e300` previously
  returned zero for a transition whose analytic probability is about 0.632.
  The corresponding red test failed before the kernel began returning
  `numerical_underflow` when a relevant rate ratio is zero or subnormal.
  An effect whose rate-time product itself underflows and a zero timestep
  remain accepted.
- The final rule includes terms through the number of states minus one before
  using the existing absolute Poisson-tail tolerance, subject to floating-point
  underflow. It retains the bounded term estimate but extends the bound to at
  least the number of states. The ratio guard explicitly fails closed rather
  than claiming accurate results for that numerical range.
- Final `cargo test --locked -p innovate-core --test semi_markov_kernels --test
  inference_failure_contracts -j 2` passed 15 plus 3 tests, with none ignored
  or filtered. Rust/Cargo 1.99.1; root Cargo.lock SHA-256
  `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
  Source SHA-256
  `7cfceac81e023ddb4210bd9597d5459944610da7aa625f7a286dd2472afb7211`;
  test SHA-256
  `e67f453a90aca384ec6066f390ac122301ca2b51542c68c8c16a94be3dc38177`.
  Red and green logs are `uniformization-*-red.log` and
  `uniformization-final-green.log` under
  `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/`.

The existing cutoff is an **absolute** tail criterion; it is not a general
relative-error guarantee for extremely rare matrix entries. The larger term
bound can cost more for large state spaces; dense large-state performance was
not benchmarked. This focused review does not establish general numerical or
scientific acceptance. The newly explicit error code is a behavior change for
integrator review. PR #671 remained open and reported `DIRTY` at head
`070a04424dfb084758d1c0b201bf2980002ea81d`; it overlaps this Rust file.

## Remaining track acceptance

The separate synthetic Arrow comparison is a read-only source check in the
zero-relapse limit. It does not implement a tobac consumer. SM03 still needs an
accepted versioned contract for states, source/destination flow, units and
interval timing; the present row schema lacks a destination and the IPC path
copies bytes, so the spec's zero-copy wording is not established. The native
Python bindings do not expose the SM01/SM02/SM03 entry points. Nonzero relapse,
bi-exponential tunnel integration, mortality interaction, the installed tobac
consumer and the other named downstream consumer remain unqualified. The
active integrator retains shared interfaces, track records and promotion. Do not
archive the track based on this packet or the synthetic limiting case.

After the final source change, the synthetic fixture was regenerated and the
bounded read-only tobac comparison passed again (80 rows, 2 cases, 5 boundaries,
3 bins; all four malformed cases rejected). Its Arrow and JSON SHA-256s remained
`64fc30c46bf669b0ae1886f431eaf9521f1f25b8c1c94fb017ffc6b341c51f9e` and
`f0321a50af35906b2b3292e01d0dfd98c288308b4421815e4d042d4342922a84`.
The focused `innovate-tabular` cohort-interchange target also passed both tests.
These remain local source checks, not hosted or installed-consumer evidence.

A separate tobac-side test fixture is committed locally as
`593b699b67fba074a7f80718dd38b0ee77e6a7c0` on
`codex/tobac-semi-markov-parity`, in the standard Git worktree
`/Users/doughnut/.codex/worktrees/tobac-semi-markov-cli/tobac`. It passed
117 focused dynamic, fixture and workstream integration tests without skips.
The checkout's native-lineage preflight failed because
`TOBAC_LINEAGE_PYTHON` is missing, and its own Python did not match the
accepted native-runner hash. This adds a durable synthetic test, not an installed
production adapter or a native/scientific acceptance receipt.

At the final local handoff, observed Innovate main had advanced to
`cc2e4da4af9c848043b31f1191c9d96212048276`; the packet base is its ancestor
and a path-limited diff showed no main-side changes to this track's Rust source,
tests, example or handoff directory. This is not a merge or hosted check; rerun
preflight against the current main and PR #671 at the integration decision.
