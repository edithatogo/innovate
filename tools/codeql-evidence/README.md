# Historical Rust analysis contexts

CodeQL analyzes the network replay and scenario producer in their standalone
Cargo workspaces. The probes and retained fixtures are byte-identical to the
earlier contexts. The dependency backports use the maintained Jiff calendar
and Kairos entity-state adapter already qualified in the current Innovate
core. Each context retains its original Kairos revision and scheduler. The
unused historical scenario hashbrown patch is preserved in the original
manifest. [Chrono advisory](https://rustsec.org/advisories/RUSTSEC-2026-0543.html)

| Context | Original source | Dependency backport |
| --- | --- | --- |
| Network baseline | `07d6d897b3f2b57672e6c9a2d4cb54ac1dfcd6e0` | `dcec3d4d291afd3e33130ba6e7744f2570650402` |
| Network candidate | `b0a60804f6bcd407e2548197301a3976011b08e1` | `f5e378ac6a74fb62e518768030671aee04716d9b` |
| Historical scenario | `3681c8a820e7f3f852ff7429687ba3997cbcae3f` | `91fbd8b059905b20bde0e85ae0e2565cf85ef67d` |

Keep the `codex/innovate-secure-network-baseline-20261127`,
`codex/innovate-secure-network-candidate-20261127` and
`codex/innovate-secure-scenario-replay-20261127` branch tips reachable while
the active workspaces use these pins. The original
`codex/innovate-codeql-historical-candidate` branch preserves the earlier
network candidate package and its source from `ff7e077a672721bc14fe045454164766f3fa0e45`.

## Original evidence

Commit `cc2e4da4af9c848043b31f1191c9d96212048276` preserves both original
manifest and lockfile pairs byte-for-byte. The existing replay outputs,
fixture hashes, and scientific receipts retain their original source
and runtime identities.

| Frozen files | Original lock SHA-256 |
| --- | --- |
| [Network manifest](https://github.com/edithatogo/innovate/blob/cc2e4da4af9c848043b31f1191c9d96212048276/conductor/archive/rust_network_petgraph_20261115/evidence/Cargo.toml), [network lock](https://github.com/edithatogo/innovate/blob/cc2e4da4af9c848043b31f1191c9d96212048276/conductor/archive/rust_network_petgraph_20261115/evidence/Cargo.lock) | `60f50310c91b482f2e4284b3ef3038174dbd9afe401f4b399f06008ccc40b3e3` |
| [Scenario manifest](https://github.com/edithatogo/innovate/blob/cc2e4da4af9c848043b31f1191c9d96212048276/conductor/tracks/scientific_ecosystem_alignment_20261029/evidence/scenario-parity-20261113/Cargo.toml), [scenario lock](https://github.com/edithatogo/innovate/blob/cc2e4da4af9c848043b31f1191c9d96212048276/conductor/tracks/scientific_ecosystem_alignment_20261029/evidence/scenario-parity-20261113/Cargo.lock) | `ab36dbb0404f2262f97e0231b0e08702300d442272e09d75d1866186e7e127bb` |

## Maintained serializer dependencies

The active analysis packages use serde_json **1.0.157** and the non-yanked
Serde **1.0.230** family. The serializer retains `float_roundtrip`; each
context retains its historical Kairos revision and scheduler. The backing
commits change dependency manifests only. Their original whole-repository
locks are not consumer locks and do not qualify full historical checkouts.
The two standalone locks below define the maintained analysis graphs.

The Security and Quality workflow resolves both committed graphs with
`--locked`, audits both locks with `--deny warnings`, and compiles the probe
and producer targets without executing either experiment. The job also checks
that both lockfiles remain unchanged. An advisory, unmaintained/unsound
warning or yanked-package warning fails this maintained-context lane.

## Validate the active analysis contexts

```sh
cargo metadata --locked --manifest-path conductor/archive/rust_network_petgraph_20261115/evidence/Cargo.toml --format-version 1 > /tmp/innovate-network-analysis-metadata.json
cargo metadata --locked --manifest-path conductor/tracks/scientific_ecosystem_alignment_20261029/evidence/scenario-parity-20261113/Cargo.toml --format-version 1 > /tmp/innovate-scenario-analysis-metadata.json
cargo check --locked --manifest-path conductor/archive/rust_network_petgraph_20261115/evidence/Cargo.toml --bin replay-probe
cargo check --locked --manifest-path conductor/tracks/scientific_ecosystem_alignment_20261029/evidence/scenario-parity-20261113/Cargo.toml --tests
cargo audit --deny warnings --file conductor/archive/rust_network_petgraph_20261115/evidence/Cargo.lock
cargo audit --deny warnings --file conductor/tracks/scientific_ecosystem_alignment_20261029/evidence/scenario-parity-20261113/Cargo.lock
```

Dependency and compile qualification apply to these maintained analysis contexts.
They do not rerun or requalify the original scientific experiments, change the
retained fixtures or receipts, or waive release and offline-security gates.
