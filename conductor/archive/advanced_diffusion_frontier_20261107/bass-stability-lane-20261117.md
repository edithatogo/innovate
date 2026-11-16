# Frontier Bass numerical stability packet

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-frontier-demand-fix/innovate`;
  branch `codex/innovate-frontier-demand-guard`; base
  `29e3f8d5ba580dc4543cd17d43cbd9f5fef580f5`.
- A01 issue: the common Bass cumulative calculation can lose a small positive
  adoption flow, saturate incorrectly when an intermediate rate sum overflows,
  or return NaN for finite parameters. Reproduce independent analytic cases and
  retain explicit errors where the existing formulation cannot safely resolve
  the required precision. Preserve the model and ordinary parameter rules.
- Allowed paths: the `bass_cumulative` function and adjacent documentation in
  `rust/crates/innovate-core/src/domain.rs`, a new focused test target
  `rust/crates/innovate-core/tests/bass_stability.rs`, and this handoff.
  No shared plan, registry, manifest, pin or promotion is owned here.
- Draft PR #671 at `070a04424dfb084758d1c0b201bf2980002ea81d` edits other
  documentation in the same `domain.rs`; the integrator must preflight and
  preserve both lanes. Native scope is local Rust calculation only.

## Implementation and self-review

- On the unchanged source, `cargo test --locked -p innovate-core --test
  bass_stability -j 2 -- --nocapture` failed all three new cases: tiny positive
  adoption rounded to zero, an overflowing intermediate rate sum returned
  full saturation instead of the independent `tanh` result, and extreme finite
  coefficients returned `Ok(NaN)`.
- The correction forms the rate-time product before adding rates and evaluates
  the small exponential difference using `exp_m1`. It returns explicit errors
  for a subnormal rate-time product or an unrepresentable coefficient ratio,
  rather than claiming support for those numerical extremes. Zero elapsed time
  remains exactly zero. This does not prove arbitrary-precision behavior.
- `cargo test --locked -p innovate-core --test bass_stability --test
  bass_reference --test classical_fit --test properties --test
  norton_bass_validation --test competition_validation --test
  competition_conservation --test competition --test public_contract_edges
  --test repeat_use_balance -j 2` passed 56 tests, none ignored or filtered.
  This includes existing independent reference cases and two analytic
  stability examples. The longer competition target passed all 25 tests.
- Rust/Cargo 1.99.1; repo-local Python 3.15.2; root Cargo.lock SHA-256
  `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
  Source SHA-256
  `8b34034a08d5571ca7ad0a68a3ec5cbf0979ac51c43a5b0db6064b0888089e7f`;
  test SHA-256
  `e5e2ac33798788e5a456df3c419b96fcb850e33cad93527d9d77a500cd560dae`.
  Red and final logs are `frontier-bass-red.log` and `frontier-bass-green.log`
  under `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/`. Rustfmt,
  repository policy and `git diff --check` passed in their reported scopes.
- Self-review confirmed the ordinary reference cases, non-finite boundaries and
  independent special forms. Scientific validation, installed consumers, full
  coverage and hosted CI are not established. The relevant Paignia result and
  dependency gates remain open; the registry's archived label is not full-track
  completion.

## Toolchain verification and strict lint

The 56-test selection was rerun successfully with explicit Rust/Cargo 1.99.1
executables, `RUSTC`/`RUSTDOC` set to that toolchain and a fresh worktree-local
`target/`. Cargo's `.rustc_info.json` also reports rustc 1.99.1. The exact log is
`frontier-bass-pinned-199.log` in the provenance directory. This supersedes
any ambiguity from relying on the shell's default tool lookup.

The first scoped Clippy invocation failed with incompatible compiler metadata
(`E0514`) because the selected Clippy driver and discovered compiler artifacts
were inconsistent. A fresh target and explicit matching toolchain resolved that
failure. The strict `-D warnings` rerun found a competition-loop warning, which
was corrected and followed by 12 passing affected tests. A further strict rerun
still exits 101 on two baseline issues: `field_reassign_with_default` in the
unchanged `bayesian.rs` and `too_many_arguments` on the pre-existing public
Norton-Bass signature. No lint was suppressed and this is not a strict-Clippy
pass. The failed commands and full diagnostics are retained in
`frontier-clippy.log`, `frontier-clippy-pinned-199.log`, and
`frontier-clippy-review-199.log`. The configured current CI installs Clippy but
does not invoke this additional `-D warnings` check.
