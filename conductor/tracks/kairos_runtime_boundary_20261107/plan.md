# Bounded plan

Use one behaviour and no more than five files per implementation leaf.
Use the existing scientific-alignment integrator for shared source/pin
handoffs. Commands run from repository root with qualified tools; two commands
shown together are independent checks. A named future test is an explicit output,
not an assertion that the target exists today. Stop on missing contracts, toolchain
or ambiguous scientific assumptions; return a reproducer instead of guessing.

Leaf IDs are stable labels, not execution order. The explicit `Requires` fields
define the dependency graph: I01 precedes I00, then I02. I00 was inserted after
review to prepare the candidate and lock without renumbering the existing leaves.
Do not infer dependencies from numbering or document order.

The I10 receipt covers the native runtime consumer. Optional I07 qualifies
the initial static pricing game independently. Game integration follows the existing
[PR570 G01–G04/A08 programme](https://github.com/edithatogo/innovate/pull/570)
and the game provider's T17 handoff; this track does not take over that branch.
A game claim needs its accepted profile and real solver-consumer evidence, with
native replay additionally required for dynamic execution. The I07 static game
uses the standalone adapter. Each remaining leaf keeps its own acceptance criteria.

## I01: Correct the native claim boundary

- [ ] I01 Implement and verify this bounded outcome.

Alert #44 receiving integration, 17 November 2026: the Innovate integrator in
chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns the receiving worktree
`/Volumes/PortableSSD/GitHub/innovate-security-alert-44`, starting at
`74a4d0690636ca9f6e445b4d778b5e2f6488234d`. The allowed receiving files are
this plan, `rust/crates/innovate-core/src/simulation.rs`,
`tests/native/test_python_consumer.py`, and the two new lane receipts. The
source packet is `44e33d0644742945ba6b4da16cb8bf27085866df` through
`ec8b8218e2d905ca3ee1f56e8220330b3c833381`, from
`/Users/doughnut/.codex/worktrees/innovate-kairos-i01/innovate`. Its owner has
handed off a terminal scoped result and is not editing this worktree. The next
operation is exact-range preflight, integration, and targeted local and hosted
tests; it does not promote shared pins or establish track or release acceptance.

The paths and check below describe the historical adapter. The receiving
candidate instead uses the Rust simulation module and installed Python consumer
test named above; see its lane receipts for the current native claim boundary
and evidence. I01 remains pending until the integrator's exact-source and hosted
checks complete and its acceptance is reconciled.

The source packet was received at `92519488c56c7f618c1e555b353c5fc2a5a52070`
after a clean exact-range preflight. On that source, Cargo and rustc 1.99.1 ran
the locked offline Kairos and network suites: **17** and **37** passed. A wheel
built from that checkout with Maturin 1.16.0 and Python 3.15.2 had SHA-256
`4752a2dc18dec5747d68d53fd046b84e985e4b1e78e67173d5fcd5fab3e636f2`;
six selected tests passed against its isolated installed copy, including the
three provider identities and zero-dispatch boundary. Ruff and the local
repository-policy check passed. This is local macOS evidence, not cross-platform
or full-track acceptance; the integrated PR's hosted checks remain required.

Executor: specialist. Requires: none.

Files: `src/innovate/abm/kairos_contract.py`, `tests/unit/test_kairos_adapter_contract.py`.

Check: `python -m pytest tests/unit/test_kairos_adapter_contract.py -q`.

Acceptance: Source/revision/example filenames alone cannot make claims_kairos_backed_simulation true. Keep dependency-inclusion metadata distinct from actual executed native capability; coordinate with PR570 before editing.

## I00: Prepare the isolated candidate and lock

- [ ] I00 Bind the candidate dependency before locked checks.

Executor: specialist. Requires: I01 and current manifest-owner handoff.

Files: `bindings/rust/Cargo.toml`, `bindings/rust/Cargo.lock`, `conductor/tracks/kairos_runtime_boundary_20261107/candidate-selection.md`.

Checks: `cargo generate-lockfile --manifest-path bindings/rust/Cargo.toml`; `cargo metadata --locked --manifest-path bindings/rust/Cargo.toml --format-version 1`.

Acceptance: Work in an isolated consumer checkout. Select an explicit immutable candidate (initially the existing pin if appropriate), generate and review the previously absent lockfile, and record resolved provider SHA/features. I02–I09 must run against this configuration. A changed candidate remains on this branch until qualified; final promotion merges the already-tested manifest/lock, never an untested later pin edit.

## I02: Select an immutable provider and public API mapping

- [ ] I02 Implement and verify this bounded outcome.

Executor: specialist. Requires: I00 and I01.

Files: `conductor/tracks/kairos_runtime_boundary_20261107/provider-map.md`.

Check: `cargo tree --locked --manifest-path bindings/rust/Cargo.toml --edges normal`.

Acceptance: Inventory actual scheduler/entity/RNG APIs at the candidate and current pin, supported targets and consumed features. Do not invent imported types from the print-only examples. Record an upgrade/retain decision without changing pins in this leaf.

## I03: Execute a real DES example

- [ ] I03 Implement and verify this bounded outcome.

Executor: local. Requires: I02 and accepted provider APIs.

Files: `bindings/rust/examples/kairos_des_smoke.rs`.

Check: `cargo run --locked --manifest-path bindings/rust/Cargo.toml --example kairos_des_smoke`.

Acceptance: Schedule two events with a deliberate tie/cancel case through Rust, assert actual order/state and return nonzero on mismatch. Printed import strings or a successful build cannot satisfy acceptance.

## I04: Execute a real ABM state and RNG example

- [ ] I04 Implement and verify this bounded outcome.

Executor: local. Requires: I02 and accepted provider APIs.

Files: `bindings/rust/examples/kairos_abm_smoke.rs`.

Check: `cargo run --locked --manifest-path bindings/rust/Cargo.toml --example kairos_abm_smoke`.

Acceptance: Create an entity, mutate/read a component and consume a versioned Rust stream; assert deterministic identity/state/output and explicit missing-capability failure.

## I05: Specify one thin native model dispatch operation

- [ ] I05 Implement and verify this bounded outcome.

Executor: specialist. Requires: I03 and I04.

Files: `conductor/tracks/kairos_runtime_boundary_20261107/native-dispatch-contract.md`.

Check: `cargo test --locked --manifest-path bindings/rust/Cargo.toml`.

Acceptance: Name one model operation, native ABI or Rust symbols, ownership/errors and output versions. Emit separate <=5-file bridge and installed-consumer test leaves; host code only marshals/orchestrates. Do not implement an entire diffusion engine from this design task.

## I06: Make one heavy data dependency optional

- [ ] I06 Implement and verify this bounded outcome.

Executor: specialist. Requires: I02 and active manifest-owner handoff.

Files: `bindings/rust/Cargo.toml`, `bindings/rust/Cargo.lock`, `bindings/rust/src/lib.rs`, `bindings/rust/tests/minimal_kairos_features.rs`.

Check: `cargo test --locked --manifest-path bindings/rust/Cargo.toml --no-default-features --test minimal_kairos_features`.

Acceptance: New target: selected core model compiles/runs without Arrow when unused, and explicit data feature preserves the existing interchange. Qualify resolved normal/build closure; no blind dependency deletion.

## I07: Qualify the optional domain-game profile

**27 December 2026, I07 source repair.** On `87921c32`, job
`160937396413` could not import the sequential pricing builder. Restore
only `rust/crates/innovate-games/src/lib.rs` from `850ae266c` (#732).
The current manifest, lock, price-commitment test and payoff table match
the four corresponding Git blobs from #732. Recalculation with the outside
option and the two launch costs agreed with all 16 fixture profits.
Hosted `cargo test --locked --manifest-path rust/crates/innovate-games/Cargo.toml`
and the I07 replay still govern native qualification. This leaves the
continuous profile, provider revision and scientific gates unchanged.

- [~] I07 Qualify the domain-game profile. Finite pricing is verified. The
  continuous diffusion/adoption declaration and trajectory remain in #724.

Executor: specialist. Requires: UOGTO executable profile and generic Rust game package.

Files: `specs/ecosystem/uogto/innovate-game-profile.md`.

Check: `python scripts/conductor_registry_hygiene.py --json`.

Acceptance: Declare diffusion/adoption players/actions/information/payoffs and model assumptions, map UOGTO IDs and solver capability/results. No generic solver in Innovate and no mandatory Kairos dependency for static games. Registry hygiene is structural only; require a real game fixture in follow-on leaves. This optional profile has its own game-acceptance scope and is not an I10 runtime prerequisite.

The [receiving profile](../../../specs/ecosystem/uogto/innovate-game-profile.md)
records the two finite pricing cases. Native CI checks the actual application
profits, the static dependency closure and the pinned UOGTO replay. The
independent continuous competing-adoption case follows its own
[trajectory contract](https://github.com/edithatogo/innovate/issues/724).

## I08: Add a distinguishing paired-outcome regression

- [ ] I08 Implement and verify this bounded outcome.

Executor: local. Requires: existing accepted uncertainty schema and I05.

Files: `tests/unit/test_kairos_outcome_pairing.py`, `specs/ecosystem/heoml/extensions/innovate/README.md`.

Check: `python -m pytest tests/unit/test_kairos_outcome_pairing.py -q`.

Acceptance: New target specifies strategy/draw/parameter identity, time units and provenance and rejects missing/reordered pairs and incompatible perspectives. An expected baseline failure is a valid defect reproducer, not accepted runtime behaviour. I08b owns the bounded exporter fix and must integrate jointly before this target becomes a passing required gate. Innovate exports adoption outcomes; the HEOR producer owns values and Voiage owns VOI.

## I08b: Implement the paired-outcome validation in Rust

- [ ] I08b Complete the correction identified by I08.

Executor: local after the I05/I08 schema and oracle are settled. Requires: I08's settled oracle/reproducer, not a passing future implementation, and I05's native dispatch interface.

Files: `bindings/rust/src/outcome_contract.rs`, `bindings/rust/src/lib.rs`, `bindings/rust/tests/kairos_outcome_pairing.rs`, `tests/unit/test_kairos_outcome_pairing.py`.

Checks: `cargo test --locked --manifest-path bindings/rust/Cargo.toml --test kairos_outcome_pairing`; `python -m pytest tests/unit/test_kairos_outcome_pairing.py -q`.

Acceptance: Add the declared Rust module/test target for the one agreed paired-outcome profile; preserve the numeric payload and validate identity/units/value metadata. Host tests exercise the qualified Rust adapter or test marshalling only with that scope labelled; they cannot replace native validation. The existing diffusion_v1 fixture is an input contract, not an already shipped exporter. Make the positive/negative cases pass and integrate I08's red reproducer with this fix. Do not create a second simulation engine or a broad generic export framework.

## I09: Execute native replay and fail-closed installed acceptance

- [ ] I09 Implement and verify this bounded outcome.

Executor: specialist. Requires: I05 implemented leaves, I06 and I08b.

Files: `bindings/rust/tests/kairos_replay.rs`, `tests/unit/test_kairos_installed_native.py`.

Check: `cargo test --locked --manifest-path bindings/rust/Cargo.toml --test kairos_replay; python -m pytest tests/unit/test_kairos_installed_native.py -q`.

Acceptance: New targets: real installed Rust dispatch outside checkout, seeded replay, changed-action effect and missing/wrong native provider errors. Python reference results cannot substitute. Capture both consumer/provider identities once.

## I10: Review the coherent consumer contract and pin decision

- [ ] I10 Implement and verify this bounded outcome.

Executor: specialist. Requires: I00, I01, I02, I03, I04, I05, I06, I08, I08b and I09.

Files: `conductor/tracks/kairos_runtime_boundary_20261107/acceptance.md`.

Check: `python scripts/conductor_registry_hygiene.py --json; cargo test --locked --manifest-path bindings/rust/Cargo.toml`.

Acceptance: One contract/native integration review of the runtime-only scope; record actual checks and unsupported scopes, including the separate status of I07. Promote only the exact I00 candidate manifest/lock already exercised by the consumer gates after acceptance; no release, game acceptance or broader scientific promotion. Optional game availability is not a prerequisite for this receipt.

## Proportional closeout

The plan is the one detailed work record. Routine commits carry the diff and
focused result; no separate per-leaf git note, approval or evidence dossier is
needed for this track. Review the numerical/public/replay boundary and coherent
installed-consumer milestone once. Preserve required repository/hosted checks
and the original scientific completion obligations; structural checks cannot
certify runtime capability. Larger unresolved implementation tasks are split
into bounded leaves before local-model dispatch.

## I07-P: Game intake policy — 22 November 2026

- [x] Add canonical UOGTO/Paignia intake to agent and contributor guidance;
  clarify Innovate's parallel library role and gradual, parity-qualified generic
  game migration in current product guidance; verify the documentation locally.

Base: `a79a58d1be51a1c8d4968fd9a535d8b7e5992666`.
Allowed files: `AGENTS.md`, `CONTRIBUTING.md`, `conductor/product.md` and this plan.
The [intake rule](../../../CONTRIBUTING.md#game-capability-intake) requires
separate semantic and implementation dispositions for every newly identified
or changed game. Innovation/domain methods remain in Innovate; Paignia owns the
generic game core and UOGTO owns the ontology. Mature generic methods transfer
only after numerical/behavioural parity and caller compatibility, retaining the
working implementation until its replacement is qualified.

This policy step is independent of runtime implementation. It does not complete
I07, G01–G04, T17, consumer acceptance or any existing scientific/release gate.
Local documentation checks and publication status are recorded below.

Local verification: `python scripts/check_repository_policy.py` passed its local
scope; live settings were not checked. The standard-library documentation check
validated all three new local links/anchors, both canonical upstream pointers
and both sets of dispositions. Scoped `git diff --check` and staged
`git diff --cached --check` passed. No runtime tests were run for these
documentation-only changes. Remote publication, upstream-document availability
and hosted checks remain pending integration.

## Security consumer refresh — Innovate #806, 19 December 2026

This bounded dependency adoption continues
[repository-standards #56](https://github.com/edithatogo/repository-standards/issues/56)
and [Innovate #806](https://github.com/edithatogo/innovate/issues/806). The
receiving integrator owns branch `fix/issue806-provider-consumer-20261219`
from main `bf6a8fd30e2f71b31d9797f9450f3d2a160e2b24`. The existing broad
draft #716 remains separate; this packet adopts only the already qualified
provider and its necessary consumer identities. It does not mark I00–I10,
scientific capabilities, package publication or release acceptance complete.

The accepted provider is Kairos
`7f0cbe78fe18b792a8d3342d9075c6d26ce72465`, received through
[Kairos #492](https://github.com/edithatogo/kairos/pull/492), including the
Geo/Rstar changes already received through
[Kairos #528](https://github.com/edithatogo/kairos/pull/528). Its reviewed
and tested tree is `84d22b7f84d1e347e1e08e599eeb2058671d2a73`;
[native/core qualification](https://github.com/edithatogo/kairos/actions/runs/50464661465)
passed. Both provider spatial routes now use supported Geo 0.34.0 /
Geo-types 0.7.21, Rstar 0.14.0 and heapless 0.9.4. Actual consumer
resolution and native/installed qualification below remain necessary.

- [x] Adopt all five immutable Kairos manifest pins and the emitted simulation
  revision; retain the earlier checkpoint namespace and its executable fixtures.
  Align the workspace serializer family with accepted serde 1.0.230.
- [~] Regenerate only the active root and fuzz locks through Cargo's normal
  resolver; review every graph change and audit both locks under unchanged policy.
- [ ] Run the existing Kairos/network checkpoint and error cases, installed
  Python consumers, affected documentation contracts and exact-head hosted gates.
- [ ] Receive under ordinary protection, remeasure Scorecard, distinguish
  active fixes from historical lock matches and reconcile #806/#56.

The first source leaf is limited to `Cargo.toml`,
`rust/crates/innovate-core/Cargo.toml`,
`rust/crates/innovate-core/src/simulation.rs` and this plan. The lock leaf
changes `Cargo.lock` and `fuzz/Cargo.lock` plus this record. Current
documentation fingerprints will be reassessed in a separate bookkeeping leaf.
All historical reproduction locks, original review receipts and separate
scientific/release/offline-security holds remain intact.

### Local source and graph qualification

The official minimal Rust/Cargo 1.99.1 distribution was installed in an
isolated task runtime after verifying the release manifest and all component
SHA-256 values. CPython 3.15.2 and pytest 9.2.0 were selected in the owned
`.venv-native`. Normal resolver commands all exited zero:

```sh
cargo update -p serde --precise 1.0.230
cargo update -p pin-project-lite --precise 0.2.19
cargo update --manifest-path fuzz/Cargo.toml -p serde --precise 1.0.230
cargo update --manifest-path fuzz/Cargo.toml -p pin-project-lite --precise 0.2.19
cargo metadata --locked --format-version 1
cargo metadata --locked --manifest-path fuzz/Cargo.toml --format-version 1
```

Actual locked metadata contains 286 root packages and 205 fuzz packages.
Each graph replaces 20 package records, including all six resolved Kairos
crates; no same-identity package record changes. Both resolve the single
Rstar 0.14.0 / heapless 0.9.4 route, Geo 0.34.0 / Geo-types 0.7.21, the
Serde 1.0.230 trio and pin-project-lite 0.2.19. All five other tracked
Cargo lock inputs, including both historical reproduction locks and the
separately named old candidate lock, remain byte-identical to the base.

The seven scientific-review contract tests and 50 JOSS readiness tests
passed. The 68-input scientific-review checker, 14-input/three-edition
JOSS checker, repository policy, Conductor hygiene and development
migration checks passed. The submission-readiness command still exits 1
for the unapproved working draft; the release command still exits 1 for
the same 38 scientific obligations. No qualification flag was relaxed.

These are source and resolver results, not native execution or clean
security-audit claims. Current-source hosted native/replay, installed
consumer, audit, documentation and protected checks remain required. Use
the existing manual CI lane for the outside-checkout source-distribution
and wheel consumer. Final hosted and receiving receipts will be linked in
Innovate #806 and canonical repository-standards #56; their acceptance
includes preserving the historical inventory distinction.
