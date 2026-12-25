# R04 joint-draw metadata review

- Writer: chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-r04-draw-metadata/innovate` (app-managed).
- Branch: `codex/innovate-r04-draw-metadata-20261117`.
- Base: `cc2e4da4af9c848043b31f1191c9d96212048276`.
- Scope: `rust/crates/innovate-tabular/src/lib.rs`, `rust/crates/innovate-tabular/tests/joint_draw_roundtrip.rs`, and this lane-specific handoff. Shared schemas, plans, registry, dependency pins, main, and hosted operations remain with the integrator.
- Native service/object scope: none. Next operation: finish the affected source checks and hand the bounded fix to the repository integrator.

This review is an upstream prerequisite for the open E02 decision handoff; it
does not itself mark R04's wider acceptance or E02 complete.

## Finding and correction

`decode_joint_draws` read `schema_version` and `dependence` only from row zero,
then discarded the same columns on later rows. A syntactically valid IPC file
could therefore contain an unsupported or missing later schema version, or a
different or missing later dependence label, while the returned bundle falsely
claimed uniform metadata. The decoder now requires every row to carry the same
non-null version and dependence label before it constructs the bundle.

The independent malformed-input test constructs Arrow IPC records with two
different draw identities. Before the fix, all four cases were accepted: mixed
schema, null schema, mixed dependence and null dependence. After the fix, those
cases are rejected in both IPC-file and IPC-stream encodings; an existing valid
bundle round-trips through both encodings. This is structural validation, not
proof that a declared dependence label correctly describes the statistical
model.

## Validation

- Toolchain: Rust/Cargo 1.99.1; Cargo.lock SHA-256
  `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
  Cargo ran locked and offline, with one build job, incremental compilation
  disabled and development debug information disabled.
- Red command: `cargo test --locked --offline -p innovate-tabular --test
  joint_draw_roundtrip joint_draw_ipc_rejects_inconsistent_or_null_bundle_metadata
  -- --nocapture`. One test failed, naming all four accepted malformed file
  cases; the other two tests were filtered out.
- The same failed-test selector passed after the fix. After adding IPC-stream
  coverage, `cargo test --locked --offline -p innovate-tabular --test
  joint_draw_roundtrip` passed all **3** tests, and `cargo test --locked
  --offline -p innovate-tabular` passed all **26** crate integration tests
  with no failures or ignored tests. The empty unit/doc-test groups do not add
  to that count.
- `cargo fmt --all --check` and `git diff --check` passed before the final
  receipt update. The runtime/test patch SHA-256 is
  `5d0351ce822b91fb4894132e8cec7fbf81a51691136cc1f100df28d15c5e22a8`.
- Strict `cargo clippy --locked --offline -p innovate-tabular --all-targets --
  -D warnings` did **not** pass: compilation stopped in unchanged
  `innovate-core` at `bayesian.rs:946` (`field_reassign_with_default`),
  `models/competition.rs:72` (`needless_range_loop`) and
  `models/norton_bass.rs:15` (`too_many_arguments`). The competition correction
  already exists in this chat's separate frontier branch; the other findings
  require their own bounded resolution. No lint was suppressed or relaxed.

No new released artifact, standalone installed consumer, cross-platform
matrix or hosted gate is claimed. The repository integrator owns promotion.
