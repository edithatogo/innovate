# Frontier competing-product validation packet

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-frontier-demand-fix/innovate`;
  branch `codex/innovate-frontier-demand-guard`.
- Base: `fe187470886f9c372eca195219e7afe4e63d7070` (the same chat's prior
  reviewed demand and repeat-use packets). Current observed Innovate main is
  `cc2e4da4af9c848043b31f1191c9d96212048276`.
- A04 issue: non-finite entry times and interactions are not validated, and
  non-finite computed pressure or rates can be masked by the nonnegative clamp.
  Reproduce and guard invalid inputs and unrepresentable arithmetic while
  preserving finite signed interactions, launch timing and the existing
  shared-capacity boundary.
- Allowed files: `rust/crates/innovate-core/src/models/competition.rs`, a new
  focused `rust/crates/innovate-core/tests/competition_validation.rs`, and
  this handoff. Registry, shared plan, manifests, pins, other owners' files,
  provider acceptance and promotion remain outside this lane.
- Draft Innovate PR #671 at `070a04424dfb084758d1c0b201bf2980002ea81d` also
  edits documentation in the source file. The integrator must preflight both
  lanes and reconcile descriptions before promotion.
- The existing archive location and registry checkbox do not establish G01–G04,
  A07/A08 or provider/scientific completion. No native service scope is owned.

## Implementation and self-review

- Tests-first command `cargo test --locked -p innovate-core --test
  competition_validation -j 2 -- --nocapture` on the base plus the new test
  returned one pass and two failures: a NaN launch time was accepted and an
  overflowing adoption total returned zero rates. The test also covers all
  three non-finite launch/interaction values, pressure/rate overflow, signed
  suppression, timing and saturated-market behavior.
- The correction validates all finite entry times and interaction coefficients
  without forbidding signed interactions, rejects non-finite totals/pressure/
  output rates, clips finite negative pressure before multiplication, and returns
  zero at an exhausted market after input validation. Existing saturation and
  pre-entry conventions remain; it does not infer empirical validity.
- `cargo test --locked -p innovate-core --test competition_validation --test
  competition_conservation --test repeat_use_balance --test public_contract_edges
  -j 2` passed 18 tests (3 + 4 + 6 + 5), none ignored or filtered, using Rust
  and Cargo 1.99.1. Repo-local Python 3.15.2, rustfmt, repository policy,
  Conductor registry-link hygiene and `git diff --check` passed within their
  reported scopes. Live settings, full coverage and hosted CI were not checked.
- Root Cargo.lock SHA-256
  `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`;
  competition source SHA-256
  `8843836c1ea02e54a77a1f7abcd5b1e1c037af1b8c49cfb8e6dce771f4a4e1b9`;
  test SHA-256
  `aabc409daf3aa8739535f68d9ecba162b182fc1566682371020691a34e21bc2d`.
  Red and final logs are `frontier-competition-red.log` and
  `frontier-competition-final.log` under
  `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/`.
- Self-review confirmed the finite signed-interaction and saturation fixtures;
  this is local software evidence, not a full independent numerical or
  scientific qualification. A04's broader empirical/reference obligations remain.

## Current game-provider blockers

Paignia PR #27 merged at `ad3e1932469fcdfe3c13a5182a4e79b4448e4fbf`, resolving
one previously reported dependency conflict. Innovate PR #674 owns the current
candidate manifest and lock update; its source remains unmerged. On observed
Innovate main, the standalone games manifest pins Paignia `5103675` while its
lock still identifies `da5e620`, so the existing locked consumer is not accepted.
Paignia T17.01's complete result envelope remains open and its coordinator
retains the related core/contract paths and PR #26; G02, the Innovate adapter,
and downstream G03/G04 are not thereby qualified.

Two existing adapter claims also require correction before G02 acceptance:
`PROVIDER_VERSION` is taken from Innovate's package version rather than the
Paignia package, and `innovate-games -> innovate-core` transitively requires
five non-optional `kairo-ecs-*` crates despite the adapter's no-Kairos claim.
These are source/manifest findings, not an installed-consumer or graph test.
The provider's held public result contract and the active dependency owner
retain their paths; this packet does not rewrite either interface or their locks.
