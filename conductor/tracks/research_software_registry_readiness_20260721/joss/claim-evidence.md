# JOSS working-draft claim register

Edition dated 26 December 2026. Source baseline
`70428406c75e056a21b81b9330883de47b087841` and development version `0.7.0a1`.
Applies to [paper.md](paper.md) and [paper.bib](paper.bib), not the legacy
manuscript or an eventual submitted version. Relevant input bytes and this
manuscript edition are identified in [source-snapshot.json](source-snapshot.json).
Hash equality preserves identity, not truth or scientific acceptance.

## Permitted source-supported wording

| ID / section | Claim and evidence class | Supporting source | Limit and revision trigger |
| --- | --- | --- | --- |
| C01 / Summary | Rust computation with Python, Julia and R interfaces; source architecture | [README](../../../../README.md), [product](../../../product.md), [core manifest](../../../../rust/crates/innovate-core/Cargo.toml) | Does not establish equivalent packaging, complete interfaces, correctness or supported platforms. Reassess when source/manifest changes. |
| C02 / Summary | Sixteen bounded native model families and 38 retained obligations; source inventory | [README](../../../../README.md), [migration ledger](../../../../migration-ledger.json) | No complete-family, stable-release or empirical-validity claim. Update counts only from the new ledger and accepted inventory. |
| C03 / Statement of need | Bass first-purchase diffusion and Fisher–Pry substitution as methodological context | Verified primary entries `bass1969` and `fisher1971` in [paper.bib](paper.bib) | These sources do not validate Innovate's implementation or applications. Do not infer adopters from service-use or stock measures. |
| C04 / State of the field | Mesa, NDlib and PyMC address simulation, network diffusion and Bayesian modelling | Verified primary entries `mesa2025`, `ndlib2018`, `pymc2023`; [reference checks](README.md#reference-verification) | Contextual comparison only. No current-version coverage, speed, accuracy or superiority ranking without an equivalent-workload experiment. |
| C05 / Software design | Polars tables, copying IPC, LazyFrame collection, IPC decoder validation limits and current Julia/R transport limitations; source contract | [README](../../../../README.md), [native guide](../../../../docs/astro-site/src/content/docs/native-migration.md), [tabular source](../../../../rust/crates/innovate-tabular/src/lib.rs) | Do not advertise zero-copy or equivalent R/Julia tabular distribution. Recheck when the implementation or distribution changes. |
| C06 / Software design | Reuse of Rust numerical packages, including vendored paths and the core publication hold, with explicit Kairos/Voiage ownership | [core manifest](../../../../rust/crates/innovate-core/Cargo.toml), [product](../../../product.md), [README](../../../../README.md) | A dependency declaration or data boundary is not accepted provider integration. Current Kairos pin must have its own receipts. |
| C07 / Software design | Unsupported operations fail explicitly; model-specific validation is not universal untrusted IPC validation | [native guide](../../../../docs/astro-site/src/content/docs/native-migration.md), [release gates](../../../release-gates-20261107.md) | The time-ordering example refers to documented model time grids, not every table or IPC row. This documents the intended/implemented boundary without claiming universal negative-test or scientific coverage. Relevant accepted tests remain necessary. |
| C08 / AI disclosure | ChatGPT with GPT-6 Astra Pro assisted this draft's source checks and preparation | This preparation work and [README](README.md) | Limited to this increment. Full software/paper history and human verification remain unknown; only authors can confirm their activities. |

## Claims withheld pending evidence

| ID | Withheld assertion | Required evidence / owner |
| --- | --- | --- |
| P01 | Innovate has demonstrated version-bound research impact | Actual research workflow/publication, source version, inputs and outputs. Maintainer and existing research owners supply the factual linkage; synthetic tests and future plans do not suffice. |
| P02 | Current native software is feature-complete, scientifically qualified or ready for release | Existing #556, migration ledger, Q01–Q05 and integrator acceptance at the selected source/artifact identities. All 38 obligations remain required. |
| P03 | Predictive, causal, uncertainty, scalability or performance superiority | Corresponding existing V01–V04/M01–M05/inference protocols, frozen comparisons, independent references, failure denominators and accepted results. |
| P04 | More than six months of publicly available iterative development has been established for submission | Public availability and development chronology with releases/issues/PRs and dates; a repository creation timestamp alone is insufficient. |
| P05 | Author list, affiliation, funding, conflicts, rights and human AI review are confirmed | Authors' own factual declarations. The current metadata are provisional; this draft cannot attest on their behalf. |
| P06 | SWH archival, RRID approval, JOSS submission/acceptance or archive DOI is complete | Actual provider/editorial records and identifier resolution under [readiness.json](../readiness.json). Local validation and structurally plausible identifiers are insufficient. |

## Source review on 26 December 2026

The [previous snapshot](../evidence/source-review-20261226.previous-snapshot.json)
preserves the earlier draft and source fingerprints. Eleven of the fourteen
source files at the new baseline match those fingerprints. The other three
affect the following claims.

- **C01 and C06.** The workspace lock now records 268 packages. UUID 1.30.0
  adds `uuid-rng-internal`. The lock updates transitive dependencies and
  keeps the same Kairos revision and local numerical packages. These changes
  leave the division of work between providers intact.
- **C05 and C07.** Joint-draw IPC decoding now rejects missing or inconsistent
  schema versions and dependence values on each row. This narrows the accepted
  input. The manuscript's limits on semantic validation and the Julia and R
  adapters still apply.
- **C02 and C05.** Relative to the recorded CI digest (the workflow after
  `08a3e9c0`), three jobs move from Rust 1.100.0 to 1.101.0 and the installer
  action pin changes. The binding checks and the 38 migration obligations
  keep their existing scope.

The manuscript retains its scientific claims and updates the date and
source reference. P01–P06 remain withheld. Earlier render and test records
cover their original revisions. This edition awaits rendering, human review,
release qualification and any author or editorial decision.

## Provider refresh reassessment on 19 December 2026

This edition assesses source `8e8c04a297e68ddbb7e755b0e1f2f9cb69b2696f`,
which receives main `63b395c477ebec71dafe1d16397ae518a6cf8bfc` into the
previously checked PR head `20ec2e0e485807a50ed5853e82a068b1039b5e9d`.
All fourteen declared source inputs were compared byte-for-byte with that
immutable commit. Three inputs change from the earlier `e571b563` edition:

- The root manifest updates Serde to 1.0.230 and preserves serde_json 1.0.157,
  `float_roundtrip`, the workspace/standalone boundaries and vendored patches.
- The core manifest preserves the direct Kairos scheduler, state, RNG, types
  and DES roles at provider `7f0cbe78fe18b792a8d3342d9075c6d26ce72465`.
  The direct-state adapter remains the implementation described by the native
  guide; the unused ABM wrapper is not restored.
- The resolved active lock contains 267 packages and preserves the provider
  and dependency updates received from main. Its unused ABM spatial closure
  remains absent. A smaller dependency closure does not establish scientific
  or release acceptance.

The separately reviewed simulation source changes only its reported provider
and the checkpoint-compatibility comment. The checkpoint namespace remains
`d56863505d938feb069af88a737eb7668113d14b`; the implementation no longer
claims the old and new provider sources are identical. Existing DES, ABM and
network checkpoint fixtures and installed-consumer checks must qualify this
receiving source. The unchanged tutorial limits replay to the tested runtime.

C01-C08 retain their bounded wording and P01-P06 remain withheld. Earlier
hosted, numerical, rendering and source-review evidence retains its original
revision; none is reassigned to this provider update. The source hashes and
manuscript integrity checks establish identity and preparation consistency,
while scientific, human, release and submission decisions remain outstanding.

## Earlier merged-source reassessment on 19 December 2026

The earlier edition assessed merged source
`e571b563868e9bd701c4f3ff6f587181bf591461`, receiving main
`bf6a8fd30e2f71b31d9797f9450f3d2a160e2b24` into the PR #684 source
`421143483ad12a6277e0362a17cb42470b9704a8`. The fourteen declared source
inputs were compared with that immutable Git commit. Ten retain their previous
fingerprints; the four changed inputs were reviewed against C01-C08:

- The active Cargo lock and core manifest add the existing adopter algorithm's
  `num-bigint` dependency and replace the unused Kairos ABM wrapper with direct
  pinned scheduler/state APIs. The source still delegates entity storage,
  components and event dispatch to Kairos. Removing the wrapper's spatial
  dependency closure does not establish a new provider or security qualification.
  The current serde_json 1.0.157 requirement remains intact.
- The native guide describes Kairos entity state and event dispatch without
  naming the unused ABM wrapper. Its admission, waiting-order, replay, IPC and
  binding limitations retain their existing scope.
- The migration ledger marks adopter classification qualified against its
  retained November scientific receipt. That historical receipt keeps its
  original source and scope. All 38 entries remain required; this manuscript
  review adds no current-source scientific acceptance, and the release gate
  remains closed while other obligations are incomplete.

The current CI source is unchanged from the recorded I07 temporary-environment
repair. C01-C08 retain their bounded wording and P01-P06 remain withheld.
The source and edition fingerprints identify this reassessment only. Hosted
checks must qualify the receiving PR head; historical PDFs, renders and test
receipts are not transferred to the new edition. Official rendering, visual
review, research use, author decisions and submission remain outstanding.

## CI and active-fuzz dependency reassessment on 18 December 2026

The reviewed source is `48579b9a7c6ec929d72fe622488f9a3428df41af`, extending PR #796.
All fourteen declared source inputs were retrieved at that immutable revision
and their normalized UTF-8 hashes recomputed. Relative to the 17 December
edition, only `.github/workflows/ci.yml` changes. Its I07 step now places the
temporary Python environment and staged ontology in a unique runner temporary
directory. Provider identity, locked dependency installation, interpreter
assertion, numerical-verifier arguments, Cargo target and output receipt remain
unchanged. The existing Julia/R commands and their qualification limits are
unchanged.

The separate active fuzz lock now uses the same serde_json 1.0.157 version and
registry checksum as the active root lock. The Security and Quality workflow
adds locked fuzz-graph validation and its previously omitted RustSec audit.
Neither change alters a declared scientific implementation or supplies new
numerical, empirical, release, author or provider acceptance. Historical
reproduction inputs retain their exact prior bytes.

C01-C08 retain their bounded wording; P01-P06 remain withheld and all 38
migration obligations remain required. Two local inert-tool shell regressions
passed on CPython 3.15.2 before the executor outage. The I07 workflow and test
were reconstructed with matching recorded SHA-256 values. The final source
still requires its hosted checks; no post-outage native or Cargo execution is
claimed. This edition needs its own official render and visual review.

## Serde JSON dependency reassessment on 17 December 2026

The active workspace manifest and Cargo lock update serde_json from 1.0.154
to 1.0.157. Comparison of all fourteen tracked source inputs found only those
two inputs changed. C01 and C06 retain their architecture, dependency-reuse
and provider-acceptance limits: a serializer patch does not establish native
or scientific qualification. C02, C05 and C07 retain their inventory, IPC,
binding and model-validation limits because their supporting implementation
and ledger inputs are unchanged. The two historical Cargo manifests changed
by the updater are restored to their recorded base contents; their old test
and evidence receipts are not attributed to the new dependency.

C01–C08 retain their bounded wording and P01–P06 remain withheld. All 38
migration obligations remain required. Current-head native build, test and
security Actions must still qualify the dependency update. Historical PDF
and render receipts retain their original identities; this edition still
requires its own official render and visual review.

[PR #796](https://github.com/edithatogo/innovate/pull/796) assesses source commit
`512a8662c2f3f87976611aced4fb08374a157eb3`. The unchanged tracked inputs were compared byte-for-byte
using their normalized UTF-8 SHA-256 fingerprints.

## Reconciled security source reassessment on 27 November 2026

The combined source retains the reviewed Kairos state and scheduler integration,
the current development tools and the native CI workflow. The regenerated fuzz
lockfile follows the same core dependency graph. The draft's existing claim
limits and all 38 release obligations still apply.
[PR #684](https://github.com/edithatogo/innovate/pull/684)

## Actions dependency reassessment on 27 November 2026

The reviewed native CI workflow updates the pinned Harden Runner and
tool-installer actions. The existing native test matrix, commands and
acceptance conditions remain in effect. The other thirteen source
fingerprints match the previous assessment. The claim dispositions retain
their existing scope. [PR #711](https://github.com/edithatogo/innovate/pull/711)

## Zizmor dependency reassessment on 26 November 2026

The manifest updates the development-only Zizmor pin to `1.33.1`. The
runtime dependency declarations and the other thirteen reviewed inputs
match the previous assessment. The locked tool produced the same workflow
audit result as `1.32.0` with the repository's existing configuration.
The existing claim and evidence dispositions still apply.
[PR #719](https://github.com/edithatogo/innovate/pull/719)

## Ruff dependency reassessment on 26 November 2026

The manifest changes the development-only Ruff pin to `0.17.6`, leaving
the runtime dependency declarations and the other thirteen reviewed inputs
as recorded. The locked install, lint and formatting checks passed on
Python `3.15.2`. The existing claim and evidence dispositions still apply.
[PR #710](https://github.com/edithatogo/innovate/pull/710)

## Notebook hook dependency reassessment on 26 November 2026

The notebook hook update changes one of the fourteen reviewed inputs. The
manifest raises the development-only pin to `0.9.2`. The lock retains the
tool's dependency on `nbformat`, and the runtime dependency declarations
match the previous assessment. On Python `3.15.2`, the repository hook
preserved notebook source and removed execution output and empty cells.
C01–C08 and P01–P06 retain their existing scope. Registry outcomes and
submission remain pending. The PDF receipt identifies its earlier edition.
[PR #708](https://github.com/edithatogo/innovate/pull/708)

## Security integration source reassessment on 26 November 2026

Four of the fourteen source inputs changed since the dependency follow-up.
The core manifest and lock retain the Jiff and Polars backports and narrow the
Kairos dependency to the existing entity state and scheduler crates. The
native guide describes that same ownership boundary. The ledger still
requires all 38 obligations and preserves the earlier adopter receipts at
their recorded source. C01, C05, C06 and C07 retain their scope. The other
ten source inputs retain their previous fingerprints. P01–P06 remain pending.

## Source reassessment on 26 November 2026

The [dependency follow-up](https://github.com/edithatogo/innovate/commit/55221e232836b5b3ab78543e3ee7bbe7d6f5c4f1)
changes three of the fourteen reviewed inputs. The core manifest replaces
Chrono with Jiff for calendar and scenario timestamps. The workspace manifest
and lock select the vendored Polars Arrow and compute backport while retaining
the five workspace members and the standalone games crate.

C01 and C06 retain their Rust ownership, dependency reuse and registry
publication limits. C05 retains its copying IPC, table validation and binding
limits. The native calendar tests cover expanded Gregorian years, leap-second
labels and fixed-offset UTC bucketing. The Rust IPC and installed Python checks
exercise the affected interchange profile. C07 retains its model-time-grid
and untrusted-input limits. The ledger still requires all 38 obligations.
P01–P06 remain pending, and the render receipt remains tied to its earlier
edition. [Dependency qualification](../../../archive/ci_supply_chain_hardening_20261115/plan.md#innovate-696-chrono-remediation--26-november-2026)

## Source reassessment on 21 November 2026

The [T17.10 consumer candidate](https://github.com/edithatogo/innovate/pull/696)
at `5096bd3519a3a9503fefaf70af4da86656b11d3b` changes three
of the fourteen inputs reviewed on 18 November. The other eleven match their
recorded fingerprints.

| Input | Claim disposition |
| --- | --- |
| `Cargo.lock` and `rust/crates/innovate-core/Cargo.toml` | The core now links the extracted native demand implementation through the local `innovate-demand` package. C01 and C06 retain their architecture and dependency scope. |
| `.github/workflows/ci.yml` | The Linux job exercises the standalone pricing case and checks its dependency closure. The workflow declaration provides no receiving-head, research-use or release result. |

The displayed source identity follows this review. The existing render receipt
belongs to its dated source, and current rendering, author and release
decisions are pending.

## Source-to-claim reassessment: 18 November 2026

The [full independent input comparison](../evidence/evidence-acquisition-20261116/source-reassessment-20261118.md)
reviews the seven changed source inputs since `b29a1d27f54fdd08d77881ee999772fceab7c03a` and the seven
unchanged inputs, selecting main `20fe0b41b815bc926fc3d61b9672c3d4b2feb289`. Both the assessed
main and the receiving PR head have identical bytes for all fourteen inputs.
The affected claims C05–C07 are now bounded for the vendor/package publication
hold, model-time-grid versus IPC decoder-validation limits, and supplied
unit/provenance semantics. C01–C04 and C08 remain scoped as before, and P01–P06
remain withheld, including research use, scientific release, external
registration, editorial review and human attestations.

The official four-page Inara PDF generated for `b29a1d27f54fdd08d77881ee999772fceab7c03a` is retained
unchanged as **historical**. A newly rendered official-template PDF and a fresh
page-by-page visual inspection are still required for this edition. No historical
PDF hash or prior hosted pass is reattributed to these changed bytes.

## Edition acceptance

The [current source reassessment](../evidence/evidence-acquisition-20261116/source-reassessment.md)
compares the previous `57d2916` assessment with main commit
[`b29a1d27f54fdd08d77881ee999772fceab7c03a`](https://github.com/edithatogo/innovate/commit/b29a1d27f54fdd08d77881ee999772fceab7c03a).
Only one of the fourteen tracked source inputs changed: the tabular crate gained
36 field-documentation comments, with the remaining source text unchanged.
C05's copying IPC, collection and binding/distribution limitations and C07's
model-time-grid qualification therefore remain unchanged. The manuscript's only
text change in this reassessment is its visible assessed commit identifier.

The broader main advance includes Rust documentation and tests, Renovate updates
and a Paignia pin update in the excluded games crate. These changes do not
establish accepted provider integration, empirical validation, research impact
or a qualified release. C01–C08 retain their bounded wording and P01–P06 remain
withheld. All 38 migration obligations remain required. The
[preceding snapshot](../evidence/evidence-acquisition-20261116/source-reassessment.previous-snapshot.json)
and earlier render attempts retain their original identities.

The [preceding source reassessment](../evidence/source-reassessment-20261116.md) records the
comparison with main commit
[`57d2916586d107c8affe90355e453abe27f01c26`](https://github.com/edithatogo/innovate/commit/57d2916586d107c8affe90355e453abe27f01c26),
which merged #656. Four of the fourteen tracked source inputs changed. The
workspace/lock additions and benchmark target preserve C01/C06's limited
architecture and dependency claims. The appended Rust panel, joint-draw and
cohort IPC APIs preserve C05's existing binding/distribution limitations; their
presence does not complete the Julia/R adapters. C07's time-grid sentence was
made more precise because panel ingestion preserves row order.

C02's sixteen-family inventory and all 38 required migration obligations remain
unchanged. P01–P06 remain withheld. Merged source, task checkboxes and registry
entries are not a substitute for accepted empirical, installed-consumer,
release, author or editorial evidence. The
[previous snapshot](../evidence/source-reassessment-20261116.previous-snapshot.json)
and earlier render receipts retain their original source identities; the new
edition is preparation evidence only.

For a later edition, inspect changed supporting files, update each affected claim
and preserve this edition's receipt. Do not refresh hashes solely to pass a
check. Check references and metadata, render through the current JOSS-supported
route, and retain the output identity. An automated source review or successful
render is preparation evidence; scientific review, author approval and editorial
acceptance remain separate.
