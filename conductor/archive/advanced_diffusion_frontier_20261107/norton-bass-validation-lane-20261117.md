# Frontier Norton-Bass parameter and overflow packet

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-frontier-demand-fix/innovate`;
  branch `codex/innovate-frontier-demand-guard`; base
  `2718d7c57ef6dfed79e048c4549d83b8210f3d01`.
- A04 issue: the two-generation model can ignore invalid second-generation
  parameters before launch, accept invalid incremental capacity, or return
  non-finite output for otherwise finite inputs. Reproduce and correct these
  cases, including a representable large-capacity result, without altering the
  Bass equations or silently inventing a population model.
- Allowed paths: `rust/crates/innovate-core/src/models/norton_bass.rs`, new
  `rust/crates/innovate-core/tests/norton_bass_validation.rs`, and this handoff.
  Shared registry, plan, manifests, pins, other owners and promotion stay with
  the integrator. This packet is native local computation only.

## Implementation and self-review

- On the unchanged source, `cargo test --locked -p innovate-core --test
  norton_bass_validation -j 2 -- --nocapture` passed one test and failed three:
  invalid second-generation inputs were accepted before launch, a representable
  large-capacity result overflowed, and an internal NaN was masked as zero.
- The model now validates second-generation parameters and nonnegative
  incremental capacity even before launch, permits zero incremental capacity,
  scales capacity terms before adding them, and rejects non-finite internal or
  final quantities. Zero capacity preserves switching of the existing cohort.
- `cargo test --locked -p innovate-core --test norton_bass_validation --test
  competition_validation --test competition_conservation --test properties
  --test public_contract_edges --test repeat_use_balance -j 2` passed all 24
  tests, with none ignored or filtered. It includes an independent half-adoption
  large-capacity fixture and a time/launch conservation grid.
- Rust/Cargo 1.99.1; repo-local Python 3.15.2; root Cargo.lock SHA-256
  `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
  Source SHA-256
  `90cc5fbc065c602334d1ba3baebe32d816ca2dd2827396f984cc52e036a63d0c`;
  test SHA-256
  `3fc6882543622aabd80610bcca496c6e6c39d712516db96512039e766fb3dd67`.
  Red and green logs are `frontier-norton-red.log` and
  `frontier-norton-green.log` under
  `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/`. Rustfmt, repository
  policy and `git diff --check` passed within their scopes.
- Self-review: the guard rejects a non-finite Bass result; this packet does not
  repair all extreme inputs of the separate underlying `bass_cumulative`
  function. The archived parent and provider-related gates remain open.
  This is local software evidence, not scientific or hosted acceptance.
