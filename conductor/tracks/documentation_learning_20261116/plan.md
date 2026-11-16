# Implementation plan

## PR #671 main-integration follow-up — 17 November 2026

- Integration owner: chat `01a1e3e9-537d-72a0-acc9-56b9ba954680`, worktree
  `/Users/doughnut/.codex/worktrees/innovate-pr656-main-preflight/innovate`,
  branch `codex/innovate-pr671-integration-20261117`. The received PR head is
  `070a04424dfb084758d1c0b201bf2980002ea81d`; the observed main base is
  `cc2e4da4af9c848043b31f1191c9d96212048276`.
- Scope: integrate that main commit, reconcile the overlapping browser contract,
  contract tests and documentation browser specification, and record the actual
  qualification here. Preserve the original-response checks, the learning
  programme's retirement behavior and all earlier receipts. No native object or
  authentication scope is assigned to this lane.
- Next operation: merge main normally and qualify the resulting source. Release
  readiness and the dedicated offline-security lane remain separate and
  unqualified until their existing evidence requirements are met.
- The three conflict resolutions retain the PR's qualified browser files:
  the original-response capture and its negative cases are also present on main,
  while retired-route notices and their tests replace the removed version
  selector. The upstream historical-analysis contexts are retained unchanged.
- `node --test scripts/browser-contract.test.mjs
  scripts/original-response-capture.test.mjs` passed 48 tests with no skips.
  Repo-local Python 3.15.2 ran `scripts/check_repository_policy.py` successfully;
  `scripts/check_migration.py --release` continued to fail for the 38 recorded
  scientific obligations. Hosted checks and browser execution on the integrated
  head remain required.
- With `INNOVATE_DOCS_PYTHON` set to that interpreter, `pnpm test` passed all
  55 tests, `pnpm build` generated 211 pages with valid internal links, and
  `pnpm check` reported zero errors, warnings or hints. `pnpm test:browser:list`
  discovered 164 cases; this lists tests and is not a browser execution. The
  initial unconfigured invocations lacked the local interpreter and generated
  manifest respectively; the qualified commands above supplied those inputs.
- On 17 November at 09:35 AEST, GitHub CLI and Git HTTPS requests timed out
  during TLS setup; the connected GitHub app could not reach its backend and
  the internal browser did not initialize. No integrated-head push or hosted
  check was performed. Re-read the remote PR and main heads before retrying.
  The last observed Pages setting enables automatic deployment on main after
  successful documentation checks; this candidate changes the published site,
  and publication remains separate from scientific and source acceptance.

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
