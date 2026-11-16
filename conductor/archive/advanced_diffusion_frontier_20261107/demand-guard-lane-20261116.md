# Frontier demand overflow correction

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-frontier-demand-fix/innovate`.
- Branch: `codex/innovate-frontier-demand-guard`; base
  `b29a1d27f54fdd08d77881ee999772fceab7c03a`.
- Bounded issue: existing A08 logit demand can return non-finite shares as a
  successful result when finite input arithmetic overflows. Reject an
  unrepresentable computed utility and preserve stable finite softmax cases.
- Allowed files: `rust/crates/innovate-core/src/models/demand.rs`,
  `rust/crates/innovate-core/tests/competition_conservation.rs`, and this
  uniquely named handoff. No dependency, provider, public schema, shared plan,
  registry or release promotion is owned by this lane.
- PR #671 at `070a04424dfb084758d1c0b201bf2980002ea81d` edits documentation
  comments in the same demand source file. Its owner retains those edits; the
  integrator must preflight and preserve them when combining the separate lanes.
- Native scope: local Rust demand computation and focused regression only; no
  Paignia or Voiage provider mutation, publication or scientific acceptance.
- The unchanged implementation failed the new overflow regression with
  `Ok([NaN, NaN])` (2 passed, 1 failed, 1 filtered). The guard returns
  `non_finite_utility` when computed utility is non-finite, including positive,
  negative and opposing overflows; finite extreme utilities remain supported.
- Validation used Rust `1.99.1` and repo-local Python `3.15.2`, with the root
  `Cargo.lock` SHA-256 `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
  `cargo test --locked -p innovate-core --test competition_conservation -j 2`
  passed all 4 tests. `cargo test --locked -p innovate-core --test
  public_contract_edges competition_choice_and_network_reject_invalid_shapes_and_values
  -j 2` passed 1 selected test (4 filtered). Rustfmt, `git diff --check`,
  `python scripts/check_repository_policy.py`, and
  `python scripts/conductor_registry_hygiene.py --json` passed within their
  reported scopes; live settings were not checked.
- The red, green and public-contract logs are respectively
  `/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/frontier-red.log`,
  `frontier-green.log` and `frontier-public-contract.log` in that same directory.
  Source SHA-256 values: demand
  `ae45edbe2290da638655d87553f5dfaca066bebe684aad1206a6034f1bfa2c33`;
  regression target
  `dc76ad81068e9432fee8603a05ad3331dc62020c16ad41b91625222f5ef233ec`.
- Review of this bounded patch found no unresolved defect in the guard or its
  cases. The wider Frontier and integration tracks remain incomplete: A07/A08,
  G01-G04, E02 and E04 retain open provider or acceptance work. Their archive
  location and registry marker do not establish completion.
- The standalone `innovate-games` lock still resolves an older Paignia revision
  than its manifest. An online locked metadata resolution also failed on
  Paignia's `thiserror = 2.0.18` versus Kairos's `^2.0.21`. Paignia PR #27 was
  open with checks queued at head `6f27257400fb25f44603883615f30447fbc5d4e4`;
  its active owner retains the provider change and dependency promotion.
  Separately, `innovate-games/src/lib.rs` derives `PROVIDER_VERSION` from the
  adapter package version while labeling it `paignia-solve`; correct provider
  identity remains an open integration finding, not a verified runtime result.
- This packet does not establish provider acceptance, scientific validity,
  installed-consumer compatibility, hosted CI, or release readiness. The
  integrator must reconcile the same-file documentation lane before promotion.
