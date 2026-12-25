# Static game adapter claim correction

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-frontier-demand-fix/innovate`;
  branch `codex/innovate-frontier-demand-guard`; base
  `a74d3ebc`.
- Scope: correct only the Rust module documentation and add a truthful comment
  on its existing version constant in `rust/crates/innovate-games/src/lib.rs`;
  this handoff records the limits. Do not change the result API, solver,
  provider pin, manifests, lock, shared plan or other owners' files.
- Actual source evidence: `innovate-games` directly depends on `innovate-core`,
  whose current manifest declares five non-optional `kairo-ecs-*` dependencies.
  The adapter does not directly depend on `innovate-kairos`, but a Kairos-free
  dependency closure is not established. `PROVIDER_VERSION` currently comes
  from the adapter's own `CARGO_PKG_VERSION`; it is not Paignia's version.
- The adapter manifest still makes a no-Kairos claim and is owned by the active
  PR #674 dependency lane; that owner must reconcile it. The result identity
  remains incorrect in programmatic output and is not repaired by documentation.
  A correct, accepted provider result contract and immutable pin are separate
  prerequisites; G02/A08 remain open. No installed-consumer or release claim.

## Review and validation

The module now states the actual transitive Kairos dependency and warns that the
version constant is the adapter's own version. Neither statement changes runtime
behavior: automatic consumers still receive the incorrect version field. The
manifest's separate description remains owned by the dependency lane and is not
corrected here. A qualified closure, result identity and installed-consumer test
are still needed.

Rustfmt 1.99.1 initially reported two existing profit-expression formatting
changes in this excluded crate. Applying that formatter changed only those line
wraps; `rustfmt --check` and `git diff --check` then passed. Final source
SHA-256: `94b7f770b5e082f22a413c8d4ea8939dc9fda2bb21b888c267fbd37ccb29c1ad`.
No runtime test was run for this documentation-only correction; the standalone
lock remains out of sync with its manifest at this base.
