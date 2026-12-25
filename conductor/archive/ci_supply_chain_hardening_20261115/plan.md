# Plan: CI & Release Supply-Chain Hardening

## P0 Grype caller follow-up

The approved portfolio rollout adds advisory resolved Python/Cargo inventory
scans and Critical publication gates, using the immutable shared scanner.
Python release paths inspect the normalized wheel's actual embedded Rust SBOM
and a separately resolved installed Python runtime; retained hashes bind the
inventories and publication subjects. Root, games and validated vendor lock
inventories retain their distinct scope. Existing cargo-audit/cargo-deny,
repository policy, privacy checks and scientific release holds remain in place.

Local validation passed three wheel-inventory extraction controls, eleven
existing release-workflow tests and the repository-policy check. Workflow lint
and Python lint/format checks passed. These results do not establish a native
build, live repository policy or hosted publication acceptance. The scheduled
lane is explicitly current-source monitoring until the first qualified release
retains an immutable SBOM asset. Hosted caller qualification remains open.

### Grype PR #693 reconciliation — 29 November 2026

This bounded follow-up belongs to the existing public Grype PR
[#693](https://github.com/edithatogo/innovate/pull/693), originally at
`b852775fb835876795a211aee56913f97a86b3fe`. The observed receiving main is
`850ae266c049d5f22fbad9198bd8ae31b16db124`; the original PR base was
`fd7e259bb9a685d620f80907c6815d4837da3e53`. A three-way Git merge
identified one content conflict, caused by the independently appended temporal
history and this Grype section in this file. The repair moves the original Grype section and this receipt to the start
of this plan so that main's independently appended history merges unchanged.
Only this plan changes in the follow-up commit; there is no base-branch merge
or modification of executable files, release/deployment settings, dependency
inputs, scientific acceptance or another PR.

Ownership was checked against the open PRs, changed paths, reviews and comments.
PR #716 retains production dependency updates; #684 retains documentation and
policy/scientific evidence; #694 retains its bounded fuzz campaign; #690
retains its StepSecurity changes. The retained source and temporal history is
preserved as received, not requalified by this documentation repair.

The prior [source scan](https://github.com/edithatogo/innovate/actions/runs/44609561286)
passed on the old PR head and synthetic merge
`d1d0782da3f356a67e70f66102a9bee273d4509b`. Its 3 Python and 465 Cargo
identities, zero matches and database-age receipt remain historical evidence.
The old RustSec and 38-obligation readiness failures likewise describe that
old candidate; neither result establishes the new main's dependency or
scientific state. The existing acceptance owners must assess new results.

Live branch protection and rulesets require `lint`, `package`, `CodeQL`,
`Secret Scan`, `Workflow and policy lint`, `Python quality harness`,
`unit-tests-base (3.15.1)`, `Analyze (python)` and `Analyze (rust)`, with
strict branch freshness and a separate CodeQL high-or-higher/errors rule.
The required context names are recorded as observed, including the 3.15.1
label; this repair does not change them. The repository's native, RustSec,
privacy and scientific readiness checks remain independent obligations.

Verification for this plan-only repair is preservation of
both histories, the single-file diff, whitespace validation, a clean
three-way merge against the observed main, and independent read-only review.
Record the actual commit and fresh hosted results in the rollout ledger and
PR description after they exist. Keep #693 draft until current qualification,
integration and the existing acceptance gates are satisfied; do not promote
historical, queued, skipped or cancelled results into passes.

## Alert 44 isolated intake — 16 November 2026

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns the bounded candidate in
`/Volumes/PortableSSD/GitHub/innovate-security-alert-44`, branch
`codex/security-alert-44`, based on
`b29a1d27f54fdd08d77881ee999772fceab7c03a`. The allowed candidate paths are
the root and games Cargo manifests and locks, the core Cargo manifest,
`rust/vendor/`, `THIRD-PARTY-LICENSES`, `.gitattributes`, `Dockerfile`, `pyproject.toml`, `deny.toml`,
`osv-scanner.toml`, `.github/workflows/security-quality.yml`,
`.github/workflows/ci.yml`, `noxfile.py`, any narrowly required dependency
guard and its tests, the registry-readiness input record and its reassessment,
the source-derived Julia/R documentation inventory and generated reference
metadata affected by the CI workflow hash, the remote-worker closed-pipe test
needed for a deterministic native gate, and this plan. The existing repository integrator retains shared-manifest and
promotion authority; this isolated lane supplies a reviewable handoff. Other
owners and historical acceptance records remain unchanged. The next operation
is to qualify the paste-free source and distribution graphs and reconcile the
games pin with the accepted Paignia revision; this intake is not release or
scientific acceptance.

The formatting check now selects all five project workspace members without
traversing third-party path dependencies. Comparison of the derived Julia/R
inventory before refresh found only the `.github/workflows/ci.yml` source hash
changed; its Julia and R qualification commands and all structural fields are
unchanged. Refreshing that inventory does not assert fresh Julia/R execution
or validate any earlier receipt against the new hash.

The Python package still declares Apache-2.0 for project-owned code. The copied
upstream sources and notices include MIT, BSD and MPL terms; a complete review
of bundled dependency licences and the distribution-level SPDX expression is
still required before publication. This change does not qualify a release.

The first full native gate found `worker_reports_a_closed_response_pipe`
returning success in one run. The test closed the pipe reader only after
spawning the worker, leaving a window in which another concurrent spawn could
inherit a reader. The test now closes the reader before spawning, while retaining the
same expected error and exit code; no worker behavior is changed.

### Candidate evidence and remaining gates

- Paignia [PR #27](https://github.com/edithatogo/paignia/pull/27) passed its
  stable, Rust 1.75 and privacy checks at
  `6f27257400fb25f44603883615f30447fbc5d4e4`. Its receiving commit is
  `ad3e1932469fcdfe3c13a5182a4e79b4448e4fbf`; the two trees are identical.
  The games manifest and lock name the receiving commit. The same three checks
  passed on receiving main in runs `43878846017` and `43878846026`.
- Root, games and vendored-audit lock SHA-256 values respectively are
  `642a7176be4ac9fae0c633e468abfd5decdd2531c594fcdf8f3d4029c8784342`,
  `307c1c18b5d4e0beee7b9cd4d575c320045b4f71287b8fbfe1976f269d23750e`, and
  `b72b16b86c389ffb59e79044414b3501d8cfbefcae8fd6b559b17d75f0e20e6b`.
  Locked all-features metadata found `pastey 0.2.3` and no `paste` in either
  active graph. Unfiltered OSV scans of both locks and the 16-crate upstream
  audit inventory returned no findings.
- The independent review identified that ordinary RustSec checks skip path
  crates. `scripts/check_vendor_audit.py` verifies the complete upstream
  inventory and its registry-identity audit lock; the security workflow audits
  that lock and the games lock as well as the root. A seeded `paste` dependency
  failed the cargo-deny ban, and a seeded `nalgebra 0.27.0` audit entry produced
  `RUSTSEC-2021-0070`. Four inventory and licence-bundle tests passed.
- Local execution used CPython 3.15.2; the follow-up below explicitly verifies
  the Rust toolchain. The combined games suite
  passed three tests on the merged provider revision. A fresh Git-consumer
  prototype passed its closed-form control, and a wheel built from an extracted
  source distribution passed five focused NUTS and multi-generation tests.
  The development lint, types, documentation, package and security sessions
  passed. The first full Python run had 373 passes, five capability-based skips
  and a stale registry digest failure; after the documented reassessment, that
  exact failed test passed. The first `nox -s native` run failed the closed-pipe
  case described above; its five-test target passed after repair, followed by a
  successful full `nox -s native` run with one live-OECD test ignored. The
  warning-denied `cargo doc --locked --no-deps -p innovate-core -p
  innovate-tabular -p innovate-ffi` build also passed. A subsequent full
  Python run passed 374 tests with the same five capability-based skips.
- The initial wheel-content check rejected duplicate identical upstream
  licence files. The source distribution now retains each original file; the
  wheel carries a generated bundle that maps each source notice to its exact
  text, grouping only identical bytes. `check-wheel-contents` and `twine check`
  passed for the rebuilt wheel and source distribution, and five installed
  consumer tests passed. Bundle-drift tests preserve this mapping.
- Container review found that the source build context omitted the newly
  required notice bundle. The Dockerfile now copies it into both build stages
  and the remote-worker image; the scheduled container check includes and
  verifies it. No Docker client or running qualified container service was
  available locally, so container build and execution remain unverified here.
  The resulting CI workflow change alters only the archived container inputs
  and notice assertion; a structural comparison found no Julia/R inventory
  change other than the workflow hash before refreshing that inventory.
- Local actionlint 1.7.12 and the checksum-verified CI-pinned 1.7.9 both consumed
  CPU without producing a result and were interrupted after approximately two
  minutes and one minute respectively. Neither is a pass. Workflow tests passed;
  offline zizmor reported no unsuppressed findings. Hosted workflow lint on the
  exact candidate remains required. Registry publication remains blocked by
  `innovate-core`'s `publish = false` until paste-free published dependencies
  exist; release, multi-platform and scientific acceptance remain separate.
- On the first PR head, hosted workflow lint passed. Privacy run `43881472468`
  failed after Gitleaks reported zero findings; the privacy scanner emitted no
  result before the step exited, so its cause is not established. Release
  readiness run `43881472447` failed on the 38 open scientific obligations;
  the same gate failed on base `b29a1d27` in run `43864696589`. Neither is
  waived. Repeat required checks on the final head and preserve the release hold.

### Main-base and privacy follow-up — 17 November 2026

Main advanced to `cc2e4da4af9c848043b31f1191c9d96212048276` with no
overlapping paths. The read-only integration preflight compared it to candidate
`68707bddcaee4abc47f3faa9dcfbfad06490a6b2`: both worktrees were clean, with
zero overlaps, staged deletions, missing files or warnings. The app-managed
worktree request did not return a result; the verified repository's standard Git
fallback is the detached, read-only target
`/Volumes/PortableSSD/GitHub/innovate-alert44-main-preflight`. It is not an
app-managed checkout. This source branch incorporates the newer main commit;
promotion remains with the existing integrator.

Privacy run `43883637179` on the second PR head scanned all 770 selected files
without skips. Gitleaks reported no findings; Presidio reported three blocking
credit-card-pattern matches in public upstream complex-number test data.
Those fixture bytes match the published upstream crate, but the findings have
not been admitted through the shared scanner's exact nonidentifier review.
No scanner exclusion or finding waiver is applied. The hosted privacy action
also selected Python 3.12.16, whereas this repository requires Python 3.15.2;
the current [Presidio analyzer 2.2.366 metadata](https://pypi.org/project/presidio-analyzer/2.2.366/)
declares Python below 3.15. A qualified 3.15-compatible privacy route and
review of the exact nonidentifiers remain open. Do not count this job as a pass.

### Vendored sort and hosted follow-up — 17 November 2026

On candidate `25f6a76db7ca6274ff191a1a1a08d13c847aa771`, the PR's native
matrix, Julia/R matrix, package, RustSec and workflow-policy jobs passed. The
Rust CodeQL analysis completed, but its aggregate check failed on four new
high-severity invalid-pointer alerts (`#52`–`#55`) in the vendored faer sort.
Each points back to one of the empty cursor's null initializers. The PR privacy
scan covered 759 of 759 selected files and again reported three blocking matches;
release readiness retained the 38 existing scientific obligations. The offline
security jobs remained queued. None of these failures or queues was waived.

The exact-head manual CI run `43887883380` passed all jobs, including the
clean source-distribution consumer and remote-worker container build and runtime
checks. That receipt applies to `25f6a76d`, before the sort follow-up below.

The candidate initializes the two empty block-sort cursors directly from their
offset arrays. Previously, each null cursor was reset to its array in the loop
before it could be dereferenced. This changes the initializer and declaration
order only; the sort algorithm and comparisons are unchanged. `UPSTREAM.json`
records both source hashes, and `scripts/check_vendor_audit.py` verifies the
patched hash. A differential harness using Rust 1.99.1 compared upstream and
candidate output for 1,840 inputs and produced the same digest; each output was
also checked against independently sorted keys and the input value permutation.
The library-level `cargo test --offline -p innovate-core --test
vendored_faer_sort` passed its block-boundary and invalid-range tests before
the change; the `--locked --offline` rerun passed afterward. Five Python
inventory tests and repository policy passed. `nox -s security` passed its
three RustSec audits and inventory checks; `cargo deny --all-features --locked
check` and the games `check bans` both passed with existing duplicate warnings.
The full `nox -s native` session also passed with the host Rust 1.100.0
compiler, with its one live-OECD test ignored; `nox -s lint` passed. The
required rerun explicitly selected and verified both Cargo 1.99.1 and rustc
1.99.1 before running `nox -s native`; it passed with the same one ignored
live-OECD test.
The root and games all-features metadata remain paste-free. The first offline
games metadata attempt lacked the Paignia checkout; the locked online retry
passed. The root lock gained only the existing faer package as a test dependency;
all 285 package identities are unchanged, so the prior unfiltered OSV result
for that package set remains applicable. CodeQL and all relevant hosted gates
must run again on the new candidate; the findings have not been dismissed.

A fresh external Git consumer of `364d69e52a8e8ce04be05f796968128738c4d9ef`
resolved 197 packages with Cargo and rustc both verified at 1.99.1. Its lock
contains `pastey 0.2.3` and no `paste`; `cargo-audit` found no advisories. Its
closed-form Bass control passed and an invalid time was rejected. The same
consumer control also passed with the host Rust 1.100.0 compiler.

### Privacy receiving candidate — 17 November 2026

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns this isolated PR branch's
privacy receiving candidate. The allowed files are the privacy workflow and
this evidence plan; shared main integration and Innovate promotion remain with
their existing integrators. Native and authentication scope: none.

Shared standards draft PR #151 adds three exact reviews for the public matrix
fixture, with no change to scanner rules. Its candidate `cf6a3451c6828248bf99c1f53d35a246f54a4b9a`
passed hosted policy, privacy, real scanner, canary, CodeQL and workflow lint
checks. Independent review verified the three exact blob identities, the
complex-number source and real-Presidio blocking controls, including a changed
blob and a neighboring unreviewed value. The complete local Innovate changed-file
scan covered 760 of 760 files, with three reviewed matches and no blocking
privacy or secret findings; 1,145 advisory matches remained. The privacy workflow
here temporarily pinned that draft candidate solely to obtain an actual receiving
PR scan. The receiving privacy job passed on GitHub's synthetic merge of Innovate
head `3fb0cd6fa5275ff7f894dfdc8ad779f65792e35b` into base `cc2e4da4` using
Python 3.15.2; Gitleaks reported zero findings, while the hosted log did not
expose the Presidio JSON summary. A separate exact-head local scan covered 761
of 761 changed files, with three reviewed matches, zero blocking, 1,145 advisory
and no skips. Its value-free receipt SHA-256 is
`ea65a61e59e0c99a0c3ac47a487abbce3586ad1762f41c0e0fd53677fe36b537`.

At the user's direction, chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns the
bounded integration of shared PR #151 and Innovate PR #674 in the worktrees
recorded here and in the shared track; earlier integrators retain unrelated
work. Shared PR #151 merged as `c82b2658f6874127d05f825dbe9ed4747f146efd`,
whose tree is byte-identical to its tested head `4265b912`. This candidate pins
that receiving revision; post-merge shared checks and a fresh Innovate receiving
scan remain required. Release readiness and the offline security runner remain
separate open gates.

> **Dependencies:** `deny.toml` `[sources] allow-git = []` strict mode requires `rust_tabular_crates_io_20261115` and `rust_kairos_crates_io_20261115` to complete first (allow those two URLs temporarily in `deny.toml` if implementing earlier).

### Documentation and native diagnostic privacy — 17 November 2026

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns a bounded follow-up in
`/Volumes/PortableSSD/GitHub/innovate-security-alert-44`, based on
`fab4343b009e933ada4ed6460b20c336d1e5beed`. Allowed paths are the API
generator wrapper and its Node tests, the production documentation verifier and
its contract tests, the native CLI and its CLI contract tests, the documentation
ADR, and this plan. Native/authentication scope: none. The next operation is to
protect interpreter launch errors, artifact URL diagnostics and rejected native
request operations while preserving their checks, useful failure information,
and successful behavior. The scanner's coverage, image review and scientific
release acceptance remain separate open gates.

The documentation launcher now reports fixed launch diagnostics instead of the
configured interpreter path. Artifact receipt schema 3 fingerprints untrusted
URL diagnostics while retaining error codes, source routes and failure status;
invalid URLs and valueless canonical attributes also replace any old pass with a
failure receipt. Rejected native operations show the expected operation without
echoing the supplied request value. Independent review found the invalid-URL and
valueless-attribute cases; both were reproduced and covered by regression tests.

With repo-local Python 3.15.2, the 25 production-documentation contract tests
passed in both human and JSON receipt modes. All 48 Node documentation tests,
the actual API-generation `--check`, targeted Ruff and rustfmt checks, and the
locked offline Rust 1.99.1 `innovate-core` native CLI contract test passed. The
local repository-policy check passed within its documented scope. The strict
offline scanner and its parser coverage are not yet qualified; neither these
checks nor this diagnostic change establishes release readiness.

## Phase 1: `cargo-deny` & `poutine` in Security Quality Workflow
- [x] **1.1 Create `deny.toml` at repo root:** Configure `[advisories]`, `[licenses]` (SPDX allowlist), `[bans]` (duplicate/wildcards), and `[sources]` (`unknown-registry = "deny"`, `unknown-git = "deny"`). Run `cargo deny check` locally (or via `taiki-e/install-action` in CI) and verify baseline pass.
- [x] **1.2 Wire `cargo-deny` into `.github/workflows/security-quality.yml`:** Add a `cargo-deny` step alongside `cargo-audit` using SHA-pinned `EmbarkStudios/cargo-deny-action` or `taiki-e/install-action`.
- [x] **1.3 Add `poutine` workflow supply-chain check:** Add a SHA-pinned `poutine` scan step in `.github/workflows/security-quality.yml` alongside `zizmor`.
- [x] **1.4 Verify workflow lint & policy tests:** Run `uvx zizmor .github/workflows/security-quality.yml`, `python3 scripts/check_repository_policy.py`, and `pytest -o minversion=9.0 tests/workflows/test_repository_policy.py`.
- [x] **1.5 Conductor Review (Phase 1):** Run `conductor-review` on Phase 1 changes, apply any fixes, re-verify, and commit checkpoint.

## Phase 2: `Harden-Runner` on Publish Workflows
- [x] **2.1 Audit outbound endpoints for publish workflows:** Inspect `.github/workflows/pypi-publish.yml`, `crates-publish.yml`, `bindings-publish.yml`, and `conda-publish.yml` and list required allowed endpoints (GitHub, PyPI, crates.io, conda/anaconda, rustup).
- [x] **2.2 Add SHA-pinned `step-security/harden-runner`:** Add `harden-runner` (`egress-policy: audit` initially, then `block` with `allowed-endpoints` once verified) as the first step in each publish job.
- [x] **2.3 Verify workflow lint & release tests:** Run `uvx zizmor .github/workflows/*.yml` and `pytest -o minversion=9.0 tests/workflows/test_release_workflows.py`.
- [x] **2.4 Conductor Review (Phase 2):** Run `conductor-review` on Phase 2 changes, apply any fixes, re-verify, and commit checkpoint.

## Phase 3: Sigstore / in-toto / SLSA Provenance & Syft / Grype SBOM
- [x] **3.1 Add `actions/attest-build-provenance` (Sigstore + in-toto + SLSA):** Wire SHA-pinned `actions/attest-build-provenance` in `.github/workflows/bindings-publish.yml` (with `attestations: write` and `id-token: write` job permissions) for built FFI shared-library archives, and document `gh attestation verify` / `slsa-verifier` verification in release docs.
- [x] **3.2 Add `Syft` SBOM generation + `Grype` scan:** Add SHA-pinned `anchore/sbom-action` (`Syft`) and `anchore/scan-action` (`Grype`) in `.github/workflows/bindings-publish.yml` / release packaging, uploading SPDX/CycloneDX SBOMs as release artifacts.
- [x] **3.3 Run full workflow & policy verification:** Execute `uvx zizmor .github/workflows/*.yml`, `python3 scripts/check_repository_policy.py`, `pytest -o minversion=9.0 tests/workflows/test_release_workflows.py`, and `pytest -o minversion=9.0 tests/workflows/test_repository_policy.py`.
- [x] **3.4 Conductor Review (Phase 3 & Track Sign-off):** Run `conductor-review`, apply any fixes, re-verify, and mark track complete in `conductor/tracks.md`.

### Current-main reconciliation after PR 672 — 17 November 2026

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns the receiving PR 674
worktree `/Volumes/PortableSSD/GitHub/innovate-security-alert-44`, starting at
`ce7bd2acad48c1c41fc86584474bf93d1d29572b`. The bounded operation is to
integrate main `4b3d5cbb1c52b378ae2dbdd1c554d351e12f69a8`, reconcile its
generated documentation inventory, and record the resulting checks here. The
merge brings the committed main changes; manual edits are limited to the
generated inventory and this record. Native and authentication scope: none.
The scientific release and offline security gates remain open.

The read-only preflight compared clean worktrees and the merged main tree to
PR 672's tested tree; the tree IDs were identical. Git's merge preview found one
content conflict: the generated hash of `.github/workflows/ci.yml`. Regenerating
the inventory on the merged sources resolved it. With repo-local Python 3.15.2,
the inventory check, repository-policy check and pre-commit configuration
validation passed. The repository-policy, release-workflow and polyglot inventory
suites passed 19, 11 and 38 tests respectively; all 16 Node workflow tests
passed. Actionlint and Zizmor passed, with Zizmor's existing two ignored and 61
suppressed findings unchanged. These focused checks do not establish hosted
exact-head, offline-scanner or scientific release acceptance.

The post-merge main Security and Quality run `44066589564` reported a failing
RustSec advisory audit for unmaintained `chrono` (`RUSTSEC-2026-0543`) and
`chrono-tz` (`RUSTSEC-2026-0555`). These are separate from the `paste` fix and
must be rechecked on the PR head; no advisory exception has been added.

### Alert 44 temporal compatibility controls — 17 November 2026

On 18 November, the same chat continues this bounded test-only scope from
`0c9ecfd3222202fbe8b1d0e3295102d7013d09e7`. A temporary Rust 1.99.1
differential probe compared Chrono 0.4.45 with Time 0.3.55 and additionally
found that Chrono accepts unpadded month/day fields and leading whitespace
that Time's standard date parser rejects. An initial public-dispatch test
incorrectly assumed leading whitespace was accepted and failed: Innovate's
dispatcher classifies any space as a timestamp before parsing. The corrected
controls preserve accepted unpadded calendar dates and rejection of a leading
space. Do not treat the probe as a replacement or change dependency pins
without an independently qualified implementation.

With Rust/Cargo 1.99.1, explicit `PATH`, `RUSTC`, `RUSTDOC`, and the existing
worktree-local target directory, the complete `temporal_compatibility` test
binary passed all seven cases after the correction. Rustfmt and
`git diff --check` also passed. The Time probe is a temporary comparison, not a
new production dependency, and no alert or downstream-consumer resolution is
claimed from these tests.

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns this bounded candidate in
`/Users/doughnut/.codex/worktrees/innovate-pr672-security-pin/innovate`, based
on main `b74de7e678966865ea91fe00c5fe0eb15d31c20f`. Allowed files are
`rust/crates/innovate-core/tests/temporal_compatibility.rs` and this record.
Native/authentication scope: none. The next operation is to add independent
public-dispatch controls for expanded Gregorian years and timestamp handling,
using fixed expected results and malformed-input cases. These are migration
safety tests only; they do not change dependencies, waive advisories, qualify
Polars, or resolve the alert.

On 17 November the same owner extended this bounded test scope to the public
scenario-artifact import timestamp contract. The allowed files remain the test
file and this plan. The artifact stores the accepted timestamp unchanged; the
tests cover offset, fractional and leap-second forms plus invalid dates, seconds
and missing offsets. This is a migration guard, not a dependency replacement or
an assertion that the alert is fixed.

The Scorecard instance on main `b74de7e6` remains open for the informational
unmaintained advisories `RUSTSEC-2026-0543` (`chrono`) and `RUSTSEC-2026-0555`
(`chrono-tz`); both list all versions as affected and no patched version.
`cargo tree --locked --offline` confirms `innovate-core` directly uses Chrono,
while the Polars tabular dependency graph reaches both crates even with default
features disabled. A direct-only replacement therefore cannot clear the alert.
The [upstream Polars Jiff draft](https://github.com/pola-rs/polars/pull/29110)
is unmerged, based on 0.55.1 rather than the locked 0.55.2, and documents
parsing, display and date-range changes. A root Cargo patch or relabelled vendor
source would not establish a consumer-safe, advisory-free replacement.

The new public-dispatch controls use fixed Gregorian/RFC 3339 expectations for
expanded-year leap days and the existing maximum date, UTC day crossings,
fractional weekly boundaries, leap-second labels and naive/offset rejection.
An independent read-only review identified an over-restrictive test for the old
maximum and missing fractional-anchor coverage; the candidate now rejects an
impossible date instead and checks the microsecond boundary.

With Rust/Cargo 1.99.1 selected explicitly and a per-worktree target directory,
`cargo test --locked --offline -p innovate-core --test temporal_compatibility -j 2`
passed five tests. The existing native-boundary calendar selection passed three,
the offset-week selection passed one, and the internal calendar selection passed
two. `cargo fmt --check`, the local repository-policy check and Conductor registry
hygiene passed. An extra `cargo fmt --all -- --check` failed on unchanged vendored
third-party sources; it is not the repository CI formatting command. No source
or dependency has been migrated, the alert is not closed, and these checks do
not qualify all platforms, consumers or release readiness.

The later artifact-import guard passed with the five earlier controls, but its
initial command used Cargo 1.99.1 while selecting Homebrew rustc 1.100.0. A
second run pinned the 1.99.1 compiler, Cargo and rustdoc explicitly in a separate
target: all six tests passed, and Cargo's compiler metadata confirms rustc 1.99.1.
The original local compiler attribution was incorrect. The guard checks the
decoded accepted timestamp string and rejection of four malformed inputs; it
does not itself migrate or qualify a temporal library. An independent read-only
reviewer found no blocking issues in the test, while noting that the comparison
is not original JSON wire-byte proof. Explicit 1.99.1 `cargo fmt --check` and
the repo-local Python policy check also passed.

### Read-only blocker reconciliation — 22 November 2026

PR #700 head `54330fff28a81f790598361029bd5768a95a86a5` again reports the
same two unmaintained advisories in the
[RustSec job](https://github.com/edithatogo/innovate/actions/runs/45002410126/job/137146610107).
`innovate-core` still uses Chrono in `calendar.rs` and scenario timestamp
formatting/import validation. `innovate-tabular` reaches Chrono and Chrono-TZ
through Polars Arrow/compute/core 0.55.2, whose published Arrow manifest retains
a mandatory Chrono dependency. Replacing only the direct dependency would
therefore leave the audit failing.

The [Polars Jiff migration](https://github.com/pola-rs/polars/pull/29110) remains
an open draft at `e3d55b387184bf88cf61bca6acff6d8c02dfd7c5`, with 145 changed
files and declared parsing, display and date-range changes. The existing seven
`temporal_compatibility` controls already cover expanded years, the maximum
date, offsets, fractional weekly boundaries, leap seconds and artifact imports;
they were read, not rerun in this reconciliation. RustSec still lists no patched
Chrono/Chrono-TZ version and recommends Jiff or Time as alternatives. A qualified
direct migration and a qualified Polars solution remain required; this is not
a lockfile-only repair. No dependency, source, advisory exception, warning
level, test expectation or acceptance status changes in this recheck.

### Innovate #696 Chrono remediation — 26 November 2026

The temporal migration pins Jiff 1.0.3 in `236ea94e`. It preserves the
expanded Gregorian range, ISO and RFC 3339 admission, fixed-offset UTC
bucketing and serialized leap-second labels. The calendar and native boundary
controls passed 114 tests on Rust 1.100.0 and macOS arm64, with the existing
live OECD test ignored. An isolated comparison against the original Chrono
implementation matched 5,204 calendar and timestamp cases.

Commit `0c7a23ee` backports the Jiff conversions to the published Polars
Arrow and compute 0.55.2 archives. The registry audit inventory retains their
original identities, licences, and source and patch hashes. The root and
standalone fuzz locks contain neither Chrono crate, and the fuzz target
compiled under its refreshed lock. The unchanged
`cargo deny --all-features --locked check` passed advisories, bans, licences
and sources on the root lock. The source distribution also resolved with
that lock and both vendored licences present.

The isolated backport build passed 30 tabular and FFI tests and 177 tests
against an installed CPython 3.15.2 wheel, with the existing live OECD test
skipped. Qualification covers Innovate's current Polars features, adapters
and interchange contracts. Hosted qualification and scientific release
readiness are tracked on [Innovate #696](https://github.com/edithatogo/innovate/pull/696).

The follow-up assesses the same dependency source at `55221e23`. It
refreshes the working JOSS draft's three changed source fingerprints and the
documentation review of four source inputs. The API inventory now lists
both vendored Polars crates outside the workspace member scope. All 249
documentation contract tests passed, as did the JOSS snapshot and migration
policy tests and generated API reference check on Python 3.15.2. The draft
remains in review. The release command still fails closed with the same 38
scientific obligations.

## Scorecard issue 56 dependency follow-up — 18 December 2026

Canonical issue: [repository-standards #56](https://github.com/edithatogo/repository-standards/issues/56).
The existing serializer security candidate [PR #796](https://github.com/edithatogo/innovate/pull/796)
is the receiving work package. This continuation starts from its exact head
`db013cab622d4963d045da50eb1ebdb3969e4af2`, with observed main
`f6fbdd27b62cf6a363fbe0a8d598bd090e47d2c5`. One integrator owns the
continuation; the test author, documentation writer and independent reviewer
have bounded roles. The assessed source increment is
`48579b9a7c6ec929d72fe622488f9a3428df41af`.

Allowed source paths are `.github/workflows/ci.yml`,
`.github/workflows/security-quality.yml`, `fuzz/Cargo.lock`, the I07
workflow regression, existing documentation/JOSS freshness records and their
owning plans, this plan and the single raw Scorecard evidence file. Preserve
the existing root serializer upgrade, historical reproduction locks, provider
revisions, native algorithms, required checks and separate scientific/release/
offline-security holds.

- [x] Capture the current published main report and inventory existing work.
- [x] Align the active fuzz serializer version/checksum with #796's root lock;
  add locked fuzz-graph validation and the previously omitted RustSec audit.
- [x] Reuse #684's bounded I07 cache-isolation fix on this dependency candidate.
- [x] Re-review the changed documentation inputs before refreshing fingerprints.
- [~] Complete independent review and exact-head hosted source/lock/native gates.
- [ ] Receive under ordinary protection, re-measure Scorecard and reconcile
  issues against the resulting receipts.

### Baseline and three owner actions

The [raw baseline report](scorecard-20261218.json) identifies main
`f6fbdd27b62cf6a363fbe0a8d598bd090e47d2c5` at
`2026-12-18T06:10:47Z`, Scorecard v5.3.0, aggregate 7.1. Initial
retrieval and normal cache revalidation returned the same bytes. It is a live
retrieval of an existing published report, not a fresh local scan. The raw
serialization was recovered after the executor disconnected and independently
verified against its original SHA-256:
`37f45de0f893001c9c32f94af88410aa8fc903d3af9897b346cad8211735def8`.
Source: https://api.scorecard.dev/projects/github.com/edithatogo/innovate

1. Finish the serializer security update on #796. Active root and fuzz
   serde_json 1.0.154 match public advisories RUSTSEC-2026-0649, 0650 and 0659.
   The root upgrade already exists; this continuation aligns the fuzz lock to
   1.0.157 and its registry checksum, changing no other fuzz package or edge.
2. Cover the active fuzz dependency graph in the existing Security and Quality
   workflow. It now runs `cargo metadata --locked` for the fuzz manifest and
   `cargo audit --file fuzz/Cargo.lock`, alongside root, games and vendor
   audits. No new scanner, advisory ignore or workflow permission is added.
3. Complete the parent dependency transition tracked in
   [Innovate #806](https://github.com/edithatogo/innovate/issues/806).
   Root and fuzz retain heapless 0.8.0 via Rstar 0.12.2/0.13.1 and Kairos/Geo.
   Nine public advisories (RUSTSEC-2026-0574 through 0582) list >=0.9.4 as the
   patched package range. Those inventory matches do not independently prove
   reachability. Semver constraints require provider qualification; current
   Kairos main still retains the Geo/Rstar 0.12 route. The provider integrator
   owns that transition and Innovate owns accepted-revision consumer checks.
   This remains open, without an accepted-risk dismissal or speculative pin.

The Chrono unmaintained advisory RUSTSEC-2026-0543 is present in the two
historical reproduction locks and absent from active root, fuzz, games and
vendor audit locks. Historical inputs, including their serializer versions,
retain their exact identities. They may remain visible to aggregate scanners;
their presence must not be conflated with the active graph.

### Current controls and residual decisions

Current Python and Rust CodeQL analyses on the baseline SHA succeeded in
[run 50237838863](https://github.com/edithatogo/innovate/actions/runs/50237838863).
The published Scorecard snapshot predates both completions and reports 5/30
historical commits checked. Keep the existing SAST integration and remeasure
after completed receiving analysis; adding a duplicate scanner would not
repair the historical sample.

Token permissions, dependency pins, dangerous-workflow checks, fuzzing,
packaging, CI tests and security policy already score 10. Zero mandatory
human/code-owner approvals remain deliberate. The central repository's
separate alert-specific Branch-Protection exception does not dismiss an
Innovate alert. No badge application, contributor requirement, publication,
signing service or extra fuzz infrastructure is added merely for the score.
Signed-Releases is inconclusive (-1, no releases found); it does not establish
unsigned current releases. Existing fuzz campaign #694, Grype draft #693,
broader draft #684 and the 38 scientific obligations retain their gates.

### Verification receipt and execution boundary

The old I07 shell failed its restored-cache case with the same existing-
directory error as hosted CI; its fresh case passed. After the repair,
both inert-tool shell regressions passed under repo-local CPython 3.15.2.
The shell retains the provider, hash-locked installation, interpreter
assertion, Cargo target, numerical verifier and result receipt. No actual
provider/numerical execution is claimed by this harness.

The scoped documentation contract passed with 68 current source inputs,
and seven contract regressions passed on CPython 3.15.2. Original independent
review records and all bounded completion flags remain. All fourteen JOSS
source inputs were independently retrieved and hashed at the assessed source;
only the CI workflow changed from the preceding edition. The derived Julia/R
inventory changes only that workflow fingerprint, with its commands unchanged.

The executor disconnected before the complete final gates and local Cargo
qualification. Verified Rust component downloads are not a successful
toolchain setup, native build or dependency-graph check. The repaired workflow
and test were reconstructed with the exact previously tested hashes:

- CI workflow: `da4cd73bd897f559c4d7dd79e93084883f45fbfcbe5b5e3873e96825b06707f0`.
- I07 test: `86e6dbf9c7cb00e58d9b139ba541034a0529c79b5f7ea5ad92796b398e615562`.

Final-head hosted policy, documentation, locked graph, dependency audit,
native and required protection checks remain necessary. Queued or missing
results do not pass. No release, scientific or offline-security gate is waived.


### Hosted source checks and documentation lock repair — 18 December 2026

**Parent and scope.** Parent candidate
`6bc96516bb6672242f97588444fddad40cafb3ee`, existing PR #796. This
follow-up changes only `docs/astro-site/pnpm-lock.yaml` and this execution
record. The receiving integrator remains the sole writer on the candidate.

The [documentation build](https://github.com/edithatogo/innovate/actions/runs/50308929860/job/155181863924)
passed the refreshed documentation consistency gates and then stopped at
`ERR_PNPM_OUTDATED_LOCKFILE`: the manifest requested Playwright 1.66.0 while
the lock retained 1.65.1. Main commit
`85370e33895e7d3f0581c44e14be913a82816992` (#792) had changed only the
manifest on 11 December; Renovate recorded the release-age guard refusing
the newly published version at that time.

Regenerated the lock from the current candidate manifest in an isolated
temporary directory, with the repository's Node **26.15.0**, pnpm **12.23.0**,
`minimumReleaseAge=1440` and `minimumReleaseAgeStrict=true`. All materialized
manifest, configuration and vendor inputs matched their Git blob identities.
The resulting lock changes only @playwright/test, playwright and
playwright-core from 1.65.1 to 1.66.0, plus the matching peer resolution of
the unchanged @axe-core/playwright 4.14.0. Its Playwright graph matches the
previously generated graph in #740; that PR's separate axe update remains
with its existing owner.

Actual commands from `docs/astro-site`, invoking pnpm with the selected
native Node executable:

```sh
node --version                                      # v26.15.0
pnpm --version                                      # 12.23.0
pnpm config get minimumReleaseAge                   # 1440
pnpm config get minimumReleaseAgeStrict             # true
pnpm install --lockfile-only --ignore-scripts
pnpm install --frozen-lockfile --lockfile-only --ignore-scripts
pnpm install --frozen-lockfile --ignore-scripts
```

All three installation commands exited zero. Generation checked 561 lock
entries against the supply-chain policy; the actual frozen installation
installed 470 packages. Both frozen operations preserved the generated
lock bytes. Lifecycle scripts were disabled in this local dependency
verification; the existing hosted documentation build and browser checks
remain required evidence for their own scope.

Generated lock: 190,822 bytes; SHA-256
`3fb939faaaed52faafefba4700613c82de536cb71f092d35adbb64a8fffbf873`;
Git blob `24cdaeb85b29bfff7eab6490c3faede7766806d9`. No source-review
fingerprint changes arise from this lock correction: it is outside the
14 JOSS source inputs and the 68 scientific/pedagogical review inputs.
The earlier scoped JOSS source assessment remains bound to `48579b9a`.

**Hosted evidence for parent 6bc96516.** The
[Linux native job](https://github.com/edithatogo/innovate/actions/runs/50308929613/job/155181864907)
succeeded, including the actual I07 replay and receipt upload, 481 passing
Rust nextest cases (one skipped), three Rust documentation tests, 617 passing
Python tests (five skipped; 15 subtests passed), and 69 source/capability
guard tests. macOS native CI and all three Julia/R jobs also succeeded.
The [workflow/policy job](https://github.com/edithatogo/innovate/actions/runs/50308929678/job/155181863953)
passed the two I07 regressions. Package, Python quality, dependency review,
secret scanning, installed Voiage/scenario Arrow consumers and the minimum
Rust compile also passed. Windows native tests and Rust CodeQL were still
running at this record; they are not represented as passed.

The [RustSec job](https://github.com/edithatogo/innovate/actions/runs/50308929678/job/155181864060)
succeeded, including locked fuzz metadata and all four active-lock audits.
Root (286 dependencies) and fuzz (205) each reported the same nine heapless
0.8.0 `unsound` advisory warnings and four yanked releases (pin-project-lite
0.2.17 and serde/serde_core/serde_derive 1.0.229). Games (10 dependencies)
and vendor inventory (18) had no warning/advisory entries. The three
serde_json advisory IDs are absent from these active audit results.
Success under the existing policy does not close the heapless migration:
[#806](https://github.com/edithatogo/innovate/issues/806#issuecomment-7842611865)
retains the exact observed dependency warnings and provider/consumer work.

Independent source and metadata review of parent 6bc96516 found no
actionable introduced defect; all 14 JOSS source and three edition hashes
matched, along with the raw baseline, CI and regression-test hashes.
The separate release-readiness job still fails on the 38 recorded scientific
migration/acceptance obligations; offline-security remains unqualified.
Required current-head checks, ordinary protected reception and the
receiving-source Scorecard measurement remain outstanding. Their final
results belong in PR #796 and repository-standards #56; this dated
parent-head evidence must not be relabelled as final-head or release proof.

### Filelock security update qualification — 19 December 2026

**Base and ownership.** Local candidate based on
`bf6a8fd30e2f71b31d9797f9450f3d2a160e2b24`, isolated branch
`fix/filelock-security-20261219`. The receiving integrator owns existing
[PR #757](https://github.com/edithatogo/innovate/pull/757). Allowed source scope
is `uv.lock`, plus this plan entry and its unique evidence receipt.

Native uv 0.13.15 on CPython 3.15.2 selected filelock 4.7.0 in place of 4.2.9
without changing any of the other 100 locked packages or project constraints.
Official metadata confirms compatibility with all three immediate parents.
The candidate lock is Git blob `d1bd6f23e5f4736a072eca3312c4fa06ad1afe3a`.

The [qualification receipt](evidence/filelock-4.7.0-20261219.md) records exact
base and lock hashes, registry requirements and artifact identities, actual
commands, successful locked installation and metadata checks, repository-policy
results, ordinary locking/cache and virtualenv smoke checks, and the executor
wheel/disk limitations encountered before successful installation. These are
local dependency results. Current-source hosted checks and normal protected
reception remain required; this entry does not close an alert, bypass checks,
qualify scientific/release gates or alter the separately owned #808 migration.

### Combined dependency-security receiving candidate — 19 December 2026

The receiving integrator combines PR #757 head
`b2682bc055518ddef679e0627efbbad0b578ddc3` and PR #809 head
`3300613aaf2484dd17375db3f52f24ac28adfb9e` over main
`63b395c477ebec71dafe1d16397ae518a6cf8bfc`, through existing PR #757.
The three filelock paths and four CSS paths are disjoint. The complete
seven-file scope is:

- `uv.lock`
- `conductor/archive/ci_supply_chain_hardening_20261115/plan.md`
- `conductor/archive/ci_supply_chain_hardening_20261115/evidence/filelock-4.7.0-20261219.md`
- `docs/astro-site/pnpm-lock.yaml`
- `docs/astro-site/pnpm-workspace.yaml`
- `conductor/tracks/documentation_learning_20261116/plan.md`
- `conductor/tracks/documentation_learning_20261116/evidence-20261219/css-what-8.1.0.md`

Production source and workflow files remain unchanged relative to that base.
PR #809's hosted documentation result, including 164 of 164 passing browser
cases, belongs to `3300613aaf2484dd17375db3f52f24ac28adfb9e`; it is historical
evidence for that candidate, not a result for the combined receiving head.
The combined head must complete its own required hosted gates under normal
protection. Keep PR #809 and duplicate filelock PR #798 open until verified
reception, then close them as superseded. Earlier receipts retain their
original source attribution; no scientific, release or offline-security
acceptance is advanced by this consolidation.

### Alert #44 maintained historical serializer correction — 19 December 2026

**Base and scope.** PR #684 received its historical-context migration at
`05fe59da671ad0ea53a44f885770ff066e0ad5f8` while this bounded qualification
was running. Continue from that new main on
`fix/alert44-historical-serializer-20261219`. All seven affected input blobs
match reviewed PR #684 source `98a0f1ad1277c776b4e6aca2ea3fe7a039c57707`. The bounded source scope is the
two maintained analysis manifest/lock pairs, `tools/codeql-evidence/README.md`,
`.github/workflows/security-quality.yml` and this plan. The original manifest
and lock pairs remain at `cc2e4da4af9c848043b31f1191c9d96212048276`. Probe,
fixture, scheduler and scientific-receipt identities remain unchanged.

Three additive commits on the existing retained backport branches update only
the relevant dependency manifests to serde_json 1.0.157 and Serde 1.0.230,
retaining `float_roundtrip`:

- Network baseline: `dcec3d4d291afd3e33130ba6e7744f2570650402`.
- Network candidate: `f5e378ac6a74fb62e518768030671aee04716d9b`.
- Historical scenario: `91fbd8b059905b20bde0e85ae0e2565cf85ef67d`.

The 1.0.229 Serde family is yanked; 1.0.230 is the already received maintained
version. The old historical Kairos dependency requirements permit it. These
are analysis-package backports: the old whole-repository locks inside the
support commits do not qualify whole historical repository checkouts.

The bounded [Cargo generation job](https://github.com/edithatogo/innovate/actions/runs/50479411025)
uses helper source `bd941bb43c9dab91401709432d456818630926c3` and the preceding analysis
locks. It runs a targeted `cargo update -p serde_json --precise 1.0.157` in
each workspace, then locked metadata, compile-only checks and strict audits.
The job completed successfully on Rust/Cargo **1.100.0**; both compile-only
commands and both `cargo audit --deny warnings` invocations passed. The
network graph has **87** dependencies and the scenario graph **47**. Neither
project audit emitted an advisory or warning. The tool-installation warning
about cargo-audit's own pinned build dependencies is separate from those graphs.

The generated locks were compared with the preceding locks: changes are
exactly the three Innovate source pins and the four Serde/serializer package
records. All other packages and edges are byte-identical. Received generated
lock identities are:

| Context | Bytes | SHA-256 |
| --- | ---: | --- |
| Network | 20,165 | `b37b4d2a3c444d0d82ae25a29c87ce47a06c7959c24df1cd955e3f0f5dae0da1` |
| Scenario | 10,938 | `5b31967a8b6febfafadbda49c743abc5b3d59eb230898bb9c5867b5152edb5a9` |

Independent source review confirmed the additive backport manifests, retained
features, unchanged probe blobs, and workflow syntax/control preservation.
The temporary helper workflow is not part of the receiver.

The permanent Security and Quality job covers both historical analysis
graphs explicitly, using the existing pinned Rust/actions and free public
Ubuntu runner. `cargo audit --deny warnings` fails on advisory, unsound,
unmaintained and yanked-package warnings. Locked metadata and compile-only
checks detect invalid manifests or stale locks. No historical experiment is
executed. The job preserves lock bytes and introduces no scanner exclusions,
advisory exceptions, credentials, permissions or protection changes.

The owner-approved retention of the original inventory through 19 March 2027
and closure of issues #806/repository-standards#56 remain recorded in those
issues. That disposition does not accept these new contexts or waive their
validation. Source reception still requires all ordinary protected checks,
the new historical-analysis job, current CodeQL, and actual receiving-main
Scorecard/native-alert readback before any claim that #44 is fixed. Final
receiving results belong in the follow-up PR and the existing issue receipts;
this helper receipt is not relabelled as final-source hosted qualification.

**Workflow validation correction.** GitHub rejected initial candidate
`25e1a3abd0f208267cbaf2d7635b59b19ba598dc` before job creation because
`runner.temp` is unavailable in job-level `env`. The target directory is now
an isolated path relative to the checked-out repository, shared only by this
job's two Cargo contexts. No command, permission or acceptance gate changed.
The corrected candidate requires fresh hosted validation.
