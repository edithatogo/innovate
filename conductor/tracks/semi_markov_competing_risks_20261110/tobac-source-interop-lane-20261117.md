# Synthetic tobac source interoperability packet

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-semi-markov-stability/innovate`;
  branch `codex/innovate-semi-markov-stability`.
- Base: `70403ea596290005cad765991bea320c23059402`.
- Scope: a synthetic source-level check of the existing Rust SM01/SM02 and
  SM03 IPC against tobac's committed discrete cohort reference. Allowed paths:
  `rust/crates/innovate-tabular/examples/synthetic_cohort_ipc.rs`,
  `conductor/tracks/semi_markov_competing_risks_20261110/qualification/`,
  and this handoff. This packet does not change any production API, shared
  schema, dependency pin, track registry, or the tobac checkout.
- Tobac reference: clean committed code at
  `/Users/doughnut/.codex/worktrees/tobac-main-receive-20261116/tobac`,
  commit `ffeba1ee1f0b3773b0c7f8ec09dcb15a3301c103`; read only. That local
  main was 15 commits ahead of origin when inspected.
- Fixture convention: six generic states; elapsed time in years; row occupancy
  at interval boundaries; flow is total outgoing from that state in the next
  interval, zero on the terminal boundary. That convention is fixture-specific,
  not an accepted versioned production schema. Former-state duration bins use
  the zero-relapse limit and entry at the end of each interval.
- Integrator retains promotion and shared interfaces. Installed bindings,
  nonzero-relapse integration and scientific acceptance remain distinct.

## Result and self-review

At the base plus these new files, Rust/Cargo 1.99.1 ran the example with
`cargo run --locked -p innovate-tabular --example synthetic_cohort_ipc -j 2 --
<fixture-dir>` using the external target directory
`/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/target` and the
root Cargo.lock SHA-256 `2fbada0a3db416e66a1fb338ce82c4e77a53cecfed5529c20b98cc3228f00a44`.
It produced Arrow IPC via the actual Rust SM01, SM02 and SM03 functions.

The Python 3.15.2 repository-local environment used NumPy 2.5.4, SciPy 1.18.1
and Polars 2.1.0, selected from tobac's verified hash-pinned runtime lock
(SHA-256 `e1bca03724f84f85dbabb8c8d4ebf8442363071317307a7ec5d601315375e726`).
`uv pip check` passed after installing the four required hash-pinned entries.
The extracted selection's SHA-256 is
`5d610f3f9e68ca0baa6ef9e15012a6d2c27538c99c3850dbd57ef21396293e5f`.
Tobac's lock receipt verified its six inputs before installation; it is a byte
consistency check, not scientific acceptance.

The checker ran under tobac's `scripts/run_bounded.py --max-rss-mib 4096
--timeout 2400` with one BLAS thread and two Polars threads. It passed for
80 rows, two synthetic cases, five annual boundaries and three former-duration
bins, comparing actual `project_cohorts` outputs and independent exponential
closed forms. Missing rows, duplicates, swapped state labels and negative flow
were each rejected. Optimized Python (`-O`) is explicitly rejected because the
checker uses assertions. A first shell wrapper incorrectly interpreted the
expected nonzero `-O` status through `pipefail`; the corrected wrapper confirmed
the diagnostic and nonzero exit.

`cargo test --locked -p innovate-tabular --test cohort_interchange -j 2`
passed 2 tests with none skipped or filtered. Ruff 0.17.5 format and lint were
run on the checker. The producer and checker source SHA-256s are
`75846f87e025ace722f84d25eaf58f71b49da64660f0ade2d668ea93ede96a67` and
`c2cbea9828437faed7253deb1f445760609a94f3df07d0602875faed0b2aab8b`.
The synthetic Arrow and JSON output hashes are
`64fc30c46bf669b0ae1886f431eaf9521f1f25b8c1c94fb017ffc6b341c51f9e` and
`f0321a50af35906b2b3292e01d0dfd98c288308b4421815e4d042d4342922a84`.
Outputs and focused logs are in
`/Volumes/PortableSSD/innovate-kairos-provenance.oIt1cV/`.

This is source-level synthetic evidence for a zero-relapse limiting case.
The current Python native module exposes neither these kernels nor SM03; the
fixture's flow convention has not become a versioned consumer contract. It
does not qualify nonzero duration-dependent relapse, mortality interaction,
bi-exponential health effects, an installed package, hosted CI or scientific
acceptance. The track remains open. The app-managed request for an independent
`tobac` worktree did not return an operation ID or create a checkout; no files
in the existing tobac checkout were changed.
