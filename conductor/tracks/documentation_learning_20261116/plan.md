# Implementation plan

## Documentation search update, 28 December 2026

On base `d49ccbe33f560b16a9a42c7bd6ce030cdbc4b186`, PR #856 combines
Starlight DocSearch 0.9.0 with unrelated Rust changes. The workspace
compile at `d4725e661c802f7f4ccda45a5968b1682f22619a` could not resolve
Jiff 1.1.1 alongside the vendored Polars Arrow pin of 1.0.3. Historical
builds also lost their original comparison revisions and could no longer
locate the archived network candidate. The source review correctly
rejected the modified core manifest.

Keep the documentation update and its pnpm lock. Restore all three Cargo
manifests from the receiving base. A coordinated Rust update requires
compatible vendor pins, a resolved workspace lock and fresh source review.
Verify the documentation build and workspace jobs on the revised PR.
Scientific readiness remains a separate decision.

## Rust formatting and source review, 27 December 2026

Base `87921c32e8786a3cd2fc131fc678ae021198bc50`. Applied all 16 formatting
hunks reported by job `160937396429` to the four affected core modules.
The only non-whitespace change is a trailing tuple comma. String literals
match, and the migration guide still describes the same dispatcher.
Refreshed only the reviewed library fingerprint and recorded the comparison.
`python scripts/check_scientific_review_contract.py` verified 71 sources.
All seven tests in `tests/test_scientific_review_contract.py` passed locally.
The native formatter must still pass in hosted CI.

## Public Rust documentation and source review, 26 December 2026

Base `6af134dcb59d7efab26f2791b909b40ddac86495`. Job `160838231560`
reported missing public documentation. Added 35 doc comments in
`domain.rs` and the competition, demand and repeat-use modules. Only comments
changed in Rust. The native build still needs hosted verification.

`python scripts/check_scientific_review_contract.py` initially reported a
changed `innovate-core/src/lib.rs`. Reviewed the added JSON operation against
the native migration guide and the distinct 16-model discovery catalogue.
Recorded the scope and updated that one source identity. The check passed
for all 71 files. All seven cases in
`python -m unittest discover -s tests -p test_scientific_review_contract.py`
passed on CPython 3.12.14. These local checks cover consistency and source
freshness only. Native execution, reader trials and release review remain separate.

## PR #684 documentation dependency reception — 19 December 2026

- [x] Reconcile this plan when receiving main
  `6555f4a6c5ef1b8dd83b37639c785c5deb60b65d` from PR #809. Retain the
  CSS candidate receipt and all earlier integration/review histories without
  reattributing their results. The integrator owns the workspace/lock conflict
  resolution and current-head hosted qualification.
- All fourteen JOSS source files remain byte-identical to immutable source
  `8e8c04a297e68ddbb7e755b0e1f2f9cb69b2696f`, and all three edition hashes
  and 71 scientific/pedagogical source hashes remain current. The existing
  JOSS binding therefore remains accurate; no source or edition fingerprint
  was changed. Dependency-free consistency checks passed with the available
  CPython 3.12.16 interpreter as source-identity diagnostics. This does not
  replace required-runtime, native, browser or final-head hosted checks.

- [x] Validate the combined documentation dependency graph with the pinned
  Node 26.15.1 and pnpm 12.23.0 in an isolated task workspace. Frozen lock-only
  installation and normal lock regeneration both passed all 561 supply-chain
  policy entries without changing the lock bytes. Retain css-what 8.1.0 for
  both exact-parent overrides, both existing picomatch patches and hashes,
  and the strict 1,440-minute minimum release age. Full current-head hosted
  documentation and browser validation remains required.
- [x] Install all 470 packages with the frozen lock and lifecycle scripts
  disabled, then pass all 58 Node documentation tests with the verified
  Node 26.15.1 / CPython 3.15.2 executables. Ordinary selector and SVGO
  style-inlining checks pass through both consumers on css-what 8.1.0.
  Package, workspace, lock and patch files remain byte-identical afterward.

## css-what security candidate — 19 December 2026

- [x] Prepare a narrowly scoped local candidate for Dependabot alerts #197–199
  on base `bf6a8fd30e2f71b31d9797f9450f3d2a160e2b24`. The two exact-parent
  overrides resolve css-what 8.1.0 for SVGO 4.1.0 and css-select 6.0.0.
  The strict release-age policy and every other dependency remain unchanged.
  Authorized files are the documentation workspace/lock, this plan and the
  [candidate receipt](evidence-20261219/css-what-8.1.0.md).
- [x] Qualify ordinary ESM/CommonJS consumer paths with Node 26.15.1 and
  execute the normal local documentation checks with pnpm 12.23.0 and
  CPython 3.15.2: 56 Node tests, 249 Python contract tests, the 211-page build,
  type checks, 11,361 local-link checks, API/polyglot/review/content-ratchet
  gates and repository policy all passed. The registry audit reported zero
  advisories. These results are scoped to this isolated candidate.
- [ ] Complete the exact-source hosted checks, including all 164 browser
  cases. Discovery passed, but the pinned Chromium download returned HTTP
  403 and the browser suite was not executed locally. No check is waived.
- [ ] Integrate through a narrow main-based CSS PR and coordinate with the
  active documentation/security owner in PR #684. Its exact inspected head
  is `20ec2e0e485807a50ed5853e82a068b1039b5e9d`; the receipt records the two
  insertion conflicts and how to preserve its existing picomatch patches.
  No remote branch was changed by this candidate. Native alert closure,
  deployment and broader track acceptance remain unclaimed.

## PR #684 provider refresh reconciliation — 19 December 2026

- [x] Receive main `63b395c477ebec71dafe1d16397ae518a6cf8bfc` into the
  previously checked PR head `20ec2e0e485807a50ed5853e82a068b1039b5e9d`.
  The delegated writer retains ownership of this plan, the scoped review JSON
  and the three JOSS edition files. Dependency graph resolution, source commits,
  hosted execution and promotion remain with the integrator.
- Preserved the provider #806 review alongside the #684 and #796 histories.
  Reviewed the root Serde 1.0.230 update, unchanged serde_json 1.0.157 setting,
  direct-state/core/RNG/types/DES provider pins and simulation metadata against
  the existing Rust guide and Kairos tutorial. The checkpoint namespace and
  AgentState/network implementations remain unchanged; replay stays limited to
  the tested runtime. The resolved active graph contains 267 packages and omits
  the unused ABM spatial closure. Refreshed only reviewed manifest/simulation
  fingerprints; all 71 source paths are current. The JOSS edition is bound to
  merged-source commit `8e8c04a297e68ddbb7e755b0e1f2f9cb69b2696f` after
  comparing all fourteen declared inputs with that immutable Git object.
  Only the root manifest/lock and core manifest changed relative to the earlier
  source edition; the previous `e571b563` reassessment remains historical.
- The restored repo-local CPython 3.15.2 environment passed both source-record
  checkers and all 50 JOSS-readiness plus seven scoped-review regressions.
  All fourteen source and three edition fingerprints are current, and the
  six-section, 1,136-word working-draft structure remains intact.
- Earlier local and hosted passes remain evidence for their recorded heads.
  The current provider, installed-consumer and checkpoint compatibility checks
  must qualify the newly combined source before promotion. No new scientific,
  human, release or submission acceptance follows from metadata reconciliation.

Validation commands for the provider refresh:

```sh
.venv-pr684/bin/python scripts/check_scientific_review_contract.py
.venv-pr684/bin/python scripts/check_joss_readiness.py --json
.venv-pr684/bin/python -m pytest -q tests/native/test_joss_readiness.py tests/test_scientific_review_contract.py
```

## PR #684 main reconciliation — 19 December 2026

- [x] Reconcile the documentation and JOSS source records after receiving main
  `bf6a8fd30e2f71b31d9797f9450f3d2a160e2b24` into PR head
  `421143483ad12a6277e0362a17cb42470b9704a8`. The delegated documentation
  writer owns this plan, the scientific/pedagogical review JSON, and the JOSS
  paper, claim register and source snapshot only. Shared source, locks and
  promotion remain with the integrator.
- Preserved both the calendar/Kairos and December serde_json/I07 histories.
  Reviewed the merged core manifest, Kairos state adapter, native guide,
  migration ledger and active lock against the existing bounded claims. The
  guide's event/state ownership wording matches the direct Kairos APIs; the
  serde_json 1.0.157 requirement and current I07 workflow remain intact. The
  adopter ledger has 38 required entries and one historical qualification;
  no current-source scientific or release acceptance is added by this review.
- The scientific/pedagogical source checker passed for all 71 declared inputs
  and its seven standard-library regression tests passed under CPython 3.15.2.
  Existing human-validation and scientific-acceptance flags remain unchanged.
- Four declared JOSS source inputs change after reconciliation: the active
  Cargo lock, migration ledger, native guide and core manifest. The JOSS
  checker first rejected the stale source snapshot at `Cargo.lock`. After
  the integrator created merged-source commit
  `e571b563868e9bd701c4f3ff6f587181bf591461`, every one of the fourteen
  source inputs was compared byte-for-byte with that immutable Git object.
  The revised edition is bound to it; all fourteen source and three edition
  hashes pass, with the six-section, 1,136-word working-draft contract intact.
  Earlier source, PDF and render receipts keep their historical identities.
- Final validation passed all 50 JOSS-readiness regressions and seven scoped
  review-contract regressions under the repo-local CPython 3.15.2 environment.
  This completes source-record reconciliation only. Current-head hosted
  qualification, official rendering, scientific acceptance, author decisions
  and submission retain their separate gates.

Final validation commands:

```sh
.venv-pr684/bin/python scripts/check_scientific_review_contract.py
.venv-pr684/bin/python scripts/check_joss_readiness.py --json
.venv-pr684/bin/python -m pytest -q tests/native/test_joss_readiness.py tests/test_scientific_review_contract.py
```

## PR #796 manifest review follow-up — 18 December 2026

- Scope: refresh the source-review record for the existing serde_json security
  update. Base: PR #796 head `db013cab622d4963d045da50eb1ebdb3969e4af2`;
  comparison main: `f6fbdd27b62cf6a363fbe0a8d598bd090e47d2c5`.
  The delegated writer owns only `docs/contracts/scientific-pedagogical-review.json`
  and this plan. Shared CI, locks, manuscript evidence and promotion remain with
  the existing integrator.
- Reproduced the review-record failure: the only stale declared source was
  `Cargo.toml`. Independently compared the complete manifest with the immutable
  main copy returned by GitHub. Its sole change is the exact serde_json version,
  1.0.154 to 1.0.157; `float_roundtrip`, workspace members and exclusions, local
  paths, patches, toolchain requirement and profiles remain unchanged.
- Re-read the Rust guide and relevant crate manifests. The five explicit root
  members plus the demand path dependency still match the guide; standalone
  games retains its own workspace and locked test command. No guide prose, scientific
  claim, historical review or completion flag was changed. Refreshed only the
  reviewed manifest fingerprint and appended a source-scoped verification note.
- The seven scientific-review contract regressions passed with repo-local
  CPython 3.15.2. The preliminary failure was observed with Python 3.12.16;
  it is not a claim of testing in the required runtime. The final source-review
  gate passed with all 68 declared inputs current; all seven regression tests
  passed again with CPython 3.15.2 after the metadata edit.
- This follow-up does not exercise native serialization, numerical behavior,
  installed consumers, browser/reader tasks or release acceptance. Existing
  scientific, security, release and deployment gates retain their own evidence
  requirements; historical independent review remains bound to its original
  revisions.

Validation commands:

```sh
.venv-policy/bin/python scripts/check_scientific_review_contract.py
.venv-policy/bin/python -m unittest discover -s tests -p test_scientific_review_contract.py -v
```

## Calendar dependency review for PR #684

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns the documentation
review update in the PR #684 worktree
`/Users/doughnut/.codex/worktrees/innovate-pr671-ci-repair/innovate` from
`60c0593988f522495bbc867d91db3949c8086f4c`. Scope is this plan and
`docs/contracts/scientific-pedagogical-review.json`. The hosted docs build
failed on stale fingerprints for the core module and scenario execution.
Recheck the existing timestamp and replay claims against the calendar
implementation before updating the record. The separate accessibility PR
keeps its own source, browser runs and acceptance.

The integrator reviewed the private calendar adapter, aggregation and scenario
timestamp diff. UTC bucketing, the weekly anchor, the scenario import contract
and the distinction between result replay and execution timestamps still match
the guides. The four affected implementation fingerprints now cover both
calendar modules as well as the core and scenario files.
The exact locked Rust temporal suite passed all eight cases.
On Python 3.15.2 the scoped source checker and seven contract tests passed.
The frozen pnpm install, 58 content tests, 211-page Astro build, type check,
and production artifact verification passed locally.

## PR #671 source-review follow-up — 17 November 2026

- Final source-to-claim discrepancy: the Browser quality table still advertised version-selector interactions after removal of the selector. Verified the maintained browser spec asserts selector absence and tests current navigation, retirement routes and keyboard search, then corrected the claim and its 66-input scientific-review fingerprint. The previous exact-head 164/164 browser run stays scoped to 1771dffb; the amended guide needs its own hosted qualification. No native or scientific acceptance claim was added.
- Owner: chat `01a1e448-3a28-7653-a681-cd3fdb41f498` in the managed worktree
  `/Users/doughnut/.codex/worktrees/innovate-pr671-ci-repair/innovate`.
  Base: PR #671 head `304789f50541c39f2fd84fed0ca1603d382e568d`.
  Allowed files: `docs/contracts/scientific-pedagogical-review.json`, the
  formatting-only correction in `tests/native/test_documentation_conventions.py`,
  `docs/astro-site/scripts/browser-contract.test.mjs`, the related
  `docs/astro-site/tests/browser/documentation.spec.mjs`, and this plan. Native
  scope: none. Next: verify the reviewed-source follow-up and supply its scoped
  commit after the in-flight owner run ends.
- Compared four changed sources at `f3462528` with their previously reviewed
  bytes and related page claims. The four inputs are unchanged at `304789f5`.
  The review record describes each delta and its source-check limitations;
  historical independent review and qualification receipts remain unchanged.
- A separate fixture candidate at `60986c33756e0a4a5286ffb736f11636dc89f130`
  was superseded by the owner's `304789f5` fixture repair. It is retained as
  local history, not presented as the PR's implementation. Hosted checks for
  the owner's head remain in flight and must not be attributed to this follow-up.
- Focused tests of the received fixture pass locally; Ruff's format check found
  its dictionary comprehension needs formatting. The correction preserves the
  incoming fixture's behavior.
- At CPython 3.15.2, `python -m pytest
  tests/native/test_documentation_conventions.py` passed 14 tests and 15
  subtests. The seven scientific-review contract tests and the 66-input
  freshness check passed; Ruff check, Ruff format check, repository-policy check
  and `git diff --check` passed. These are local source checks, not hosted or
  native execution evidence.
- Continuing beyond the previous freshness failure, `pnpm test` found two
  `ReferenceError` failures: browser-contract tests use the exported
  `retirementEntryRoutes` and `captureInputs` without importing them. Repair the
  test imports and rerun the complete Node suite before qualifying the build.
- Browser case discovery also found the missing `retirementEntryRoutes` import
  in the browser spec. Restore that import before listing the full suite; a case
  listing is not a browser execution or accessibility qualification.
- With Node 26.13.1 and pnpm 12.21.0, the restored imports pass all 56 Node
  tests. The local Astro build produced 211 pages; `pnpm check`, the content
  ratchet and production-artifact verifier passed, with zero artifact errors.
  `pnpm test:browser:list` discovers 164 cases; browser execution remains for
  hosted CI. These local results do not certify scientific or reader acceptance.
- On the separately received head `304789f5`, hosted CI run `44082433990`
  passed the native matrix; Windows reported 443 Python passes, seven skips and
  15 passing subtests. That receipt predates this follow-up and is not an
  exact-head result for it.
- Hosted documentation run `44085118243` at follow-up head `0a5db6d7` passed
  native examples and 162 of 164 browser cases. The two navigation cases failed
  because a merge retained old version-selector interactions immediately after
  asserting that the retired selector is absent. Restore the complete browser
  specification to its previously qualified `070a0442` bytes, retaining the
  current-route, accessibility, retirement, history and search checks. A new
  full hosted browser run is required; the two failed cases are not passes.
- Both the browser spec and its Node contract test now match their `070a0442`
  versions byte for byte. The 56 Node tests, 164-case discovery, artifact
  verification and diff whitespace check pass locally after the restoration.
- PR #671 auto-merge was disabled because live branch protection does not require
  the failing RustSec and release-readiness jobs. The security advisories, 38
  release obligations and queued offline lane remain unresolved.

## Active successor after upstream archival

The merged #656 moved the predecessor to `conductor/archive`. This track keeps
its unfinished DOC-01–08 acceptance active after integration onto main `5821d8a`.
The archived predecessor and all unrelated registry entries remain intact.
New source receives fresh qualification; earlier receipts keep their actual
revisions and limitations. Shared dependency, workflow, merge and publication
ownership remains with the coordinator.

## Published integration follow-up — PR #671

- [x] Publish the implementation as draft PR #671 and close superseded PR #659.
- [x] Integrate upstream `b29a1d` by ordinary merge `b2ed945`, preserving all five
  independent upstream paths and the 16 reviewed implementation Rust blobs.
  Non-documentation source bytes equal upstream in every conflicted file.
- [x] Run the three new upstream core test targets: nine tests pass, with no
  failures, ignored or filtered cases. Retain the exact command and raw log.
- [x] Recheck scientific/notebook source consistency and the production artifact:
  source/artifact fingerprints are unchanged, with 211 pages, 11,361 local links
  and zero errors. Keep the compact comparison separate from full producer JSON.
- [x] Retain the two clean scanner results for ordinary candidate tree `dc4a4ec`;
  do not attribute that scan to the later merge or evidence-only follow-up.
- [x] Record documentation run 43866570433 and native CI 43866570444 as passing
  at `b2ed945`: 164/164 browser cases, both original-response probes, installed
  Python/Julia/R aggregation and all operating-system lanes. The
  [hosted receipts](evidence-20261116/hosted-b2ed945/README.md) preserve actual
  results separately from the unchanged pre-result integration snapshot.
- [ ] Resolve owner-held standalone games, scientific release and offline runner
  holds; retain the confirmed 16-model/22-capability release failure meanwhile.

## Final integrated qualification — base 5821d8a

- [x] Retain fresh receipts for the frozen source at
  `5821d8a38fbc6cbf3822a63474b79c07b18b5bc0`, without reattributing main69 or
  hosted5ee/178 evidence. The [integrated record](evidence-20261116/integrated-5821d8a/integrated-qualification.json)
  binds commands, source/artifact identities and raw-copy provenance.
- [x] Run 286 source tests, 50 focused installed-native tests and 55 Node tests;
  record overlapping invocation counts explicitly.
- [x] Qualify strict rustdoc for the five root-workspace crates and four fresh
  doctests against final frozen source. Retain the 17-file documentation/token
  comparison and the three authorised formatting-comma exception.
- [x] Reinstall the final native package and execute all 11 ordinary examples,
  19 public doctests, native callable documentation and the optional marimo
  notebook's two headless states/parity/export checks.
- [x] Verify 211 HTML pages, 11,361 local links, all retirement notices/history,
  current source contracts and scientific-review record freshness.
- [x] Copy final evidence verbatim and verify original raw hashes before selected
  reversible archival envelopes. Retain notebook HTML as evidence, without site
  publication. Keep earlier receipts historical.
- [!] Qualify standalone games documentation after its upstream dependency
  resolution conflict is resolved by the dependency owner. The strict command
  stopped before rustdoc; doctests were not run and no pins were changed here.
- [x] Obtain current hosted Julia/R receipts and an all-language aggregate pass
  at `b2ed945`; retain the locally incomplete receipt with its original scope.
- [x] Qualify the original-response browser repair and Windows checkout repair
  at `b2ed945`, retaining all 164 browser cases and existing budgets, identities
  and exact frozen-data checks. No documentation/public-data Windows case skips.
- [ ] Complete live revision/publication checks and the remaining human,
  scientific and curriculum acceptance in DOC-01–08.

The earlier read-only main observation `45e33cd` contained only two Renovate
workflow updates after the qualified base. Those receipts remain bound to their
recorded source; the later ordinary merge is qualified separately above.

## Authorised implementation follow-up — 16 November 2026

The maintainer authorised implementation, language-native documentation conventions
and contracts, obsolete-content removal, and open-science issue alignment. The
[implementation record](implementation-20261116.md) records the selected work,
actual verification, partial completion and remaining dependencies. Earlier
planning-only wording below describes the previous increment.

## Learning-programme intake and current status — 16 November 2026

- [x] Reconcile main 06b16671b654b4e51f158bf7d605c4286f156755, open PRs,
  documentation-owner handoff #613 and coordinator issue #624 for this planning
  increment; no open PR was returned at intake.
- [x] Refresh concurrent work before publication: #656 subsequently proposed
  archiving this documentation track. Record the active-successor/directory-move
  reconciliation required before integration; leave its shared registry edits
  with the coordinator. The native/content audit remains pinned to the stated base.
- [x] Audit the maintained tutorial/example inventory and three root legacy
  notebooks; distinguish current examples, public-data gaps and historical APIs.
- [x] Research official marimo/Astro features and publisher dataset terms; record
  compatibility tests, coverage targets, ordered work and ownership boundaries.
- [x] Incorporate the recommendations in the linked programme, curriculum, design
  and dataset records. This checks completion of planning only.
- [~] DOC-01: resolve existing browser delivery failures and publish reproducible
  documentation revision identity through the existing owner/integrator.
- [~] DOC-02: derive the model/operation/tutorial catalogue, reconcile variant
  metadata and classify legacy notebooks before promoting current coverage.
- [~] DOC-03: qualify optional marimo tooling with the exact native environment,
  then execute and export the first notebook through existing contracts.
- [~] DOC-04: admit frozen public datasets and deliver beginner/intermediate
  fitting, model-choice, forecasting and reproducibility lessons.
- [~] DOC-05: use typed Astro collections, Starlight components, scientific figures,
  equations and targeted search to present the shared catalogue and examples.
- [~] DOC-06: complete advanced model/mechanism tutorials against accepted native
  capabilities, including explicit unsupported-case teaching.
- [~] DOC-07: deliver equivalent Python/Julia/R starting routes and practical
  old-to-current migration recipes without claiming unsupported parity.
- [~] DOC-08: complete reader tasks, scoped scientific review, browser/search
  follow-ups and live artifact verification for the expanded learning programme.

Dependencies, ownership boundaries and acceptance are in the
[ordered work packages](learning-plan-20261116.md). The subsequent implementation
delivers bounded parts of every package; none meets its whole-programme acceptance
yet. The current [implementation record](implementation-20261116.md) and
[receipts](evidence-20261116/README.md) bind results to the implemented source.

- [x] Strengthen language documentation conventions and negative-case contracts;
  complete current Python runtime and Rust documentation checks.
- [x] Generate typed Astro catalogues for 16 model keys and 14 tutorial pages,
  covering all 11 registered canonical examples without inferred capability pairs.
- [x] Admit and execute the frozen Australian WDI/ITU Internet-use case, preserving
  calendar gaps, units, provenance and a baseline that outperforms both fitted curves.
- [x] Execute the optional marimo notebook on Python 3.15.2, marimo 0.25.2 and
  Polars 2.1.0; verify two cutoff states, exact ordinary-example parity and HTML export.
- [x] Promote batch, forcing/time, network-engine and Kairos simulation examples
  to focused advanced tutorials with worked tasks and limitations.
- [x] Remove 263 obsolete source files, including 17 legacy notebooks; verify
  immutable history and 141 non-indexed retirement notices at their previous URLs.
- [x] Map issue-linked community documentation requirements to checked evidence,
  retaining unmet registration/submission and substantive vignette obligations.
- [x] Complete scoped independent review and resolve unit, vintage and evaluation
  interpretation findings; retain unperformed human and empirical evaluation.
- [~] Finish browser qualification and hosted revision checks, then hand publication
  and the active-track/archive reconciliation to the sole integrator. Local browser
  launch is blocked by the workspace's socket restriction; no page test passed.

Earlier native execution was refreshed after main advanced to `69b6748`; code
snapshot `7bd5aa8` records that historical implementation. The final integrated
qualification above supersedes its local current-source scope, while preserving
the earlier outcomes and foreground browser-harness correction separately.
Existing scientific, security, release and deployment holds remain.

### Hosted baseline repair — 16 November 2026

- [x] Inspect exact-head run 43853246809 at `5ee03ddc`: Python, Julia and R
  examples pass, but both jobs reject the stale content-baseline policy digest.
- [x] Reproduce the exact ratchet failure locally, review the zero-violation
  inventory and refresh only the baseline digest. Keep accepted debt empty.
- [x] Run the exact source ratchet and 65 isolated content-contract regressions;
  verify unchanged HTML with the updated source fingerprint.
- [x] Qualify the repaired head's installed-language aggregate on run 43855078677;
  all maintained examples pass and the combined gate reports no violations.
- [~] Complete the full browser gate: the same run executes all 164 cases, with
  163 passes and one mobile prefetch-response observation failure. Preserve that
  failure until original-response capture passes at the next head.
- [x] Reproduce the Windows checkout defects; preserve frozen dataset bytes with
  scoped attributes and generate explicit UTF-8 catalogue bytes. The actual Git
  checkout regression and 44 focused cases pass locally.
- [ ] Qualify the response-capture and portability repairs through hosted browser
  and Windows execution without changing thresholds or excluding traffic.

The [hosted follow-up](implementation-20261116.md#hosted-follow-up-and-baseline-binding-repair)
distinguishes actual all-language execution from the failed aggregate policy gate,
the unattempted browser stage and the separate scientific release hold.

### Planning-baseline hosted evidence versus current receipts

At the planning baseline, [documentation run 43804385173](https://github.com/edithatogo/innovate/actions/runs/43804385173)
passed native documentation examples, Astro build/type checks and local artifact
checks. Browser qualification executed 142 cases: 140 passed and two mobile cases
failed (artifact-response mismatch and aborted script request); deployment was
skipped. This supplies current hosted language evidence within that job's scope,
not final browser, public-deployment, scientific or full platform acceptance.
Older receipts below remain attributed to their actual revisions.

The earlier baseline registry-hygiene command exited 1 for three completed tracks
under active paths. Upstream #656 archived them. The integrated successor check
now passes with eight active directories and zero missing, stale, orphaned or
wrongly targeted entries; its receipt is retained separately from the baseline.

## Prior programme history

The [archived predecessor](../../archive/documentation_quality_contracts_20261115/plan.md)
retains the 15 November implementation and verification history. This active
successor carries DOC-01–08 and their unfinished acceptance after upstream #656
archived the earlier directory. Archival is not browser, publication or scientific
completion.

## Offline SAST diagnostic privacy, 19 November 2026

Chat `01a1e448-3a28-7653-a681-cd3fdb41f498` owns the active diagnostic-output
repair in the PR #684 worktree at `12c58c52ca2caed38ad54b93e562c5c0f9a1d4a2`.
Scope is the API checker, API reference generator, production documentation
verifier, native benchmark CLI, and derived API manifest. The next operation
is focused validation and an exact hosted rescan.

Hosted diagnostic run `44423558250` scanned 174 non-Rust sources without
parser errors and reported nine Python findings. Seven are in the four active
scripts. Use fixed console outcomes and retain the existing structured report
files and failure statuses. Two findings are in hash-bound JOSS PDF setup
source evidence from #662. Keep the attested bytes and their original receipts.

The three documentation contract test modules passed on Python 3.15.2.
API generation and exact artifact verification, Ruff and repository-policy
checks passed. The initial benchmark test run required an installed native
wheel. Build it in scratch with Rust 1.100.0 and run the same affected benchmark
cases through the installed package. The four CLI changes preserve detailed
file receipts and exit outcomes. Console output carries only qualification
status and the existing separation from native and live deployment evidence.

Run `44424922110` rechecked all 174 non-Rust files. Six active findings
cleared. The other active finding points to the duplicate benchmark receipt
error, which included the caller's output path. Keep the refusal to overwrite
and the original benchmark count summary. Report the duplicate with a fixed
message. Both hash-bound JOSS findings remain.
