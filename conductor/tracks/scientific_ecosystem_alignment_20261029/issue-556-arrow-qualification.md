# Issue #556: explicit scenario outcomes at the Arrow boundary

## Scope and reconciliation

This continuation starts from main
`276c2e505a0ce26910820fe8a94a6a498f505700`. PR #554 is merged, but its
Python 3.15.1 candidate predates the authorised Rust/Polars migration. The
selected current runtime is Python 3.15.2 and Rust/Cargo 1.99.1, with locked
Polars 2.1.0 and optional PyArrow 26.0.1. Provider and dependency pins are
unchanged. The development migration check still reports 38 release obligations.

The public Python and C interfaces accept caller-supplied scenario envelopes.
Previously, indexing absent JSON `result` and `error` members yielded null,
allowing an incomplete execution or comparison to acquire `successful=true`.
Export now requires an explicit object result with null error, or null result
with an object error. A successful outer envelope must explicitly contain
`error: null`. Malformed outcomes fail before any Arrow bytes are returned.
Valid execution, error and paused rows retain their previous semantics; paused
executions remain unsuccessful. Nested JSON is preserved without converting
integer identities to floating point.

This is outcome-shape validation, not validation of every model-specific result
or error field. It does not add a result status enum, impose a new schema-version
requirement, qualify numerical models or verify caller identity.

## Executable red phase

Tests-only remote commit:
`089cea95c043b18fa15ccd770fbd1e4d8e7f0dca`,
[PR #602](https://github.com/edithatogo/innovate/pull/602).

Two local Cargo attempts were killed during dependency compilation: first
`polars-arrow` with two jobs, then `polars-core` with one job. Both exited 101
with rustc terminated by SIGKILL. No tests executed in either attempt. These
resource failures are not behavioural red evidence.

Instead, the retained release dry-run artifact from
[run 42443001407](https://github.com/edithatogo/innovate/actions/runs/42443001407)
provided an executable baseline. It was produced at
`768e9df2be85094e0b210c6600fc46abaec3b644`; it is not a build of the new PR.
Artifact ID: `13602064406`.

| Artifact | SHA-256 |
| --- | --- |
| Downloaded artifact ZIP | `1744cd0dbf9ddac2e9f5afd9ef84e8a92a2f7bf9243561950557a95424a286c9` |
| `innovate-0.7.0a1.tar.gz` | `85f3d7a52c5be98265908b3fe88a8ee373a69f3e69e4585852b1b3621ea09f23` |
| `innovate-0.7.0a1-cp315-cp315-manylinux_2_38_x86_64.whl` | `5d1f139531d0f1c397284dfe918d43021f4a6696ec39d7cae61c402f9f2acc92` |

The ZIP digest matched GitHub's artifact metadata; the wheel and sdist matched
the included `SHA256SUMS`. The following files in the sdist matched the current
pre-fix checkout byte for byte:

| File | SHA-256 |
| --- | --- |
| `rust/crates/innovate-tabular/src/lib.rs` | `157ac71b992b196ba616b3eb16fc53f614b36750814e3696ea444a5172e06e1f` |
| `rust/crates/innovate-python/src/lib.rs` | `bd29e76207ffe9ea8357fe998069606bbf71531e5b12a84dadfbb335ab303e66` |
| `bindings/python/innovate/__init__.py` | `4d93a7d5c8272814f7cfa558c0f911af4c6bd6fdc44c03fe65966c62317a307d` |
| `Cargo.lock` | `42efd1345044b445469ad0c40c8abd0288a7d123a2bd4568c578703567a8db67` |

`uv.lock` is not included in that sdist, so no archived Python-lock equality is
claimed. Python dependencies came from the current unchanged lock:

```sh
uv sync --locked --no-install-project --extra arrow --python 3.15.2
uv pip install --python .venv/bin/python --no-deps <retained-wheel>
uv pip check --python .venv/bin/python
.venv/bin/python -m pytest tests/native/test_scenario_exports.py
```

The interpreter reported CPython 3.15.2 on Linux x86_64. Both `innovate` and
`innovate._native` resolved inside the isolated environment's `site-packages`,
without checkout path injection. Dependency checking passed for 100 packages;
NumPy was absent. The focused suite reported **33 failed, 5 passed in 0.78s**.
All 33 failures were `DID NOT RAISE ValueError` for the invalid inputs. The five
passing controls included valid outcome preservation and all four optional
PyArrow file/stream readback and reverse-container round trips.

This is a retained installed-consumer red run with verified equivalence of the
affected source and native lock, not a new full-repository baseline build.

## Green verification and review

Pending execution against the changed native library. The retained wheel is not
green evidence for the fix. Existing hosted checks remain required at the final
PR head. Ruff, Rust formatting and whitespace checks passed for the tests-only
revision; current implementation checks will be recorded separately.

## Remaining acceptance and ownership

The integration coordinator owns shared CI, provider pins, manifests and main
promotion. PR #600's ensemble time-grid work and PR #590's security draft are
separate. This PR requests an integration verification/merge window after its
final required checks and review pass.

The optional PyArrow cases are executable when the existing `arrow` extra is
installed. Ordinary base CI does not install that extra; a skip is not optional
consumer qualification. A recurring optional consumer lane is a shared-CI
integration dependency, not added by this packet.

Historical ArviZ and pytest-benchmark incompatibilities remain in
`qualification.md`. Their Python numerical routes were retired by the native
migration; this work does not claim upstream compatibility fixes. Released
Arrow.jl direct-file/metadata qualification, broader installed-consumer/provider
acceptance, four historical manual scenario checks and all 38 scientific release
obligations remain open. Issue #556 and this track remain open.

## Independent ALIGN-02 qualification lane — 16 November 2026

Chat: `01a1e3d8-fb04-7010-a038-2a5478662a5d`. Worktree:
`/Users/doughnut/.codex/worktrees/innovate-arrow-qualification/innovate`,
branch `codex/innovate-align-02-arrow`, base
`69b674814513e09a683279c679b1584af8bb4214` (inspected main). The historical
red and pending-green statements above remain intact; PR #602 merged the source
correction and its later earlier-source receipt is described in PR #662.

This lane owns only the appended qualification record in this existing issue
receipt. It is a local artifact build and read-only installed-consumer/native
verification; it owns no shared manifest, pin, CI, registry, provider publication
or native tenant object. The documentation and integration owners retain their
assignments. If a source defect is found, record the exact reproduction before
selecting any separately bounded repair. Next: build an identified wheel with
the existing locked optional Arrow extra, run the focused Rust export test and
run copied Python consumer tests outside the checkout without source injection.
Do not mark the track complete from this packet.

## ALIGN-02 artifact and consumer receipt — 16 November 2026

Source commit `69b674814513e09a683279c679b1584af8bb4214`, Git tree
`7102445d7436254a1e52302530fb7696e526b0c9`. The only tracked working-tree
change was this appended receipt; source inputs were clean. The independent
`check_migration.py --source-digest` value was
`4c09b7f975d28d3d63c49f673e68ed87030b9ecf4422e32c70985b31a5e4607b`.
The Cargo.lock SHA-256 was
`f88c8d1ec38c434167f7a7c5423dd7fca7b9cd45dab64c0e8fdbe569ddd6341d`;
uv.lock SHA-256 was
`625c59ddb3df5ca7b2dfa24d40f6392805342df38f6edb77307559d6948cc9e6`.
The locked Kairos provider revision was
`a1f6283575ad26918230adc122a99b5c08fc4da3`.

Local platform: macOS 27.2 ARM64; actual CPython 3.15.2, pytest 9.2.0,
Polars 2.1.0, PyArrow 26.0.1, maturin 1.16.0 and Cargo/rustc 1.99.1.
The selected interpreter was the isolated repo-local `.venv-align`. Dependencies
were installed with `UV_PROJECT_ENVIRONMENT=.venv-align uv sync --locked
--no-install-project --extra arrow --python .venv-align/bin/python`.

A locally built, unoptimized development-profile wheel was produced with
`CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_BUILD_JOBS=1` and a
worktree-local `.target-align` Cargo target, using the verified Rust 1.99.1
toolchain. The command was `.venv-align/bin/maturin build --locked --profile
dev -j 1 -i .venv-align/bin/python -o .alignment-output`. Exit **0**. This is
evidence for the minimum compiler on this platform and this build profile,
not a release build.

| Artifact | SHA-256 |
| --- | --- |
| `innovate-0.7.0a1-cp315-cp315-macosx_11_0_arm64.whl` | `4547a4ba432ad63b89cc6f7e661df0ec55b3af53377330a146660ccd86c8440b` |
| Installed `_native.cpython-315-darwin.so` | `f5c1e93ae5bf1cabe627e01168cf6f247d77683dfe2e909c8bc9fca1cd717193` |
| Copied `test_scenario_exports.py` | `68dc0c4e12c2bda9279a9d476cac5e65ad2fc5e06474532b98ee3ab25fee2a42` |
| Copied `test_python_consumer.py` | `676748b73c52c450fb5c04ec2695f398ca57f8d3c8756f5344f57bd1cd8f3dcb` |

The wheel was installed with `uv pip install --python .venv-align/bin/python
--no-deps WHEEL`; `uv pip check` passed for 95 installed packages. Both the
Python package and native extension resolved under that environment's
`site-packages`. With copied tests and synthetic fixtures under a temporary
directory outside the checkout, `python -I -m pytest -c /dev/null --rootdir
TEMP tests/native/test_scenario_exports.py -q -ra` passed **38**, zero skipped.
This includes both file and stream round trips for executions and comparisons:
all four optional PyArrow cases executed. The same installed package and
outside-checkout setup, with `test_python_consumer.py -k 'scenario or kairos'`,
passed **14**, with 122 deselected and zero skipped. These are selected consumer
checks, not the full Python suite or a clean minimal-dependency installation.
An independent collection-only check identified the four file/stream and
execution/comparison combinations among those 38 tests. Its log SHA-256 is
`ec973e7296fca4d0b5946b8596ff09e74c1c507f449e47824299261f22969dc5`.
The copied resource-comparison and network-checkpoint fixtures matched their
source SHA-256 values `ebae6ba70709fb0f2caab7f14b6c947a8fe7e554e86248ae6eee9bc3571fc2a1`
and `c6909f78df911a1bbf066eaff61062f88ba84dd4809aed0c4c3ef7b3e09fc53f`.

The build, installed-consumer and test logs, the wheel, and downloaded hosted
receipts are retained locally under this worktree's `.alignment-output/`.
Build-log SHA-256: `03990e8a9ea5f06dcd82fe1eea6c95da203807344a54ac40037f585215e4a528`;
scenario-test log SHA-256: `715a886722a842413d511cc2ed2ddc10eeb6337c38dc539c9e6ff75d24e44801`;
consumer-test log SHA-256: `58414a3f90ed242a0fbfe98ab1fe9c6b6f1d781e82c88ca0ba291a77a3980da3`.
The installed wheel and environment are local, not published artifacts.

## Reused exact-source native evidence

[CI run 43844964716](https://github.com/edithatogo/innovate/actions/runs/43844964716)
ran against the same source revision and reports successful native jobs on
Linux x64, macOS ARM64 and Windows x64. The retained per-platform native-test
artifacts each report rustc/Cargo 1.100.0, exit 0, **413 tests passed and one
skipped**. The skipped test requires the live OECD endpoint; it is not a pass.
Each log includes eight scenario-export, 17 Kairos and 37 network cases. Their
actual execution supports those bounded source/platform checks, not full
provider, model or scientific acceptance.

The Linux and macOS receipts report Cargo.lock SHA-256 `f88c8d1e...`; Windows
reports `3036b3f8b8794fb20cd3f5851dd0677cb1dd29ec7b78a937aa52aa7313c27085`.
Transcoding the checked-in LF lockfile to CRLF produced exactly that Windows
hash; the different raw hashes must still be retained in their respective
receipts. The downloaded test-log hashes for Linux/macOS/Windows are,
respectively, `4c7df668fdf5df8ef96eb9e8ed69d859253c4acf20186b66e38714d0e1d538ab`,
`a1531960b06f91bfd6c179082a99f1a79b1fd01936178e3120611d140e358a61`, and
`50ebea2465e3a378f0f394bf7a24ef5a179b1f9ac883dbd51cedb0bc2b8cee3a`.
Ordinary hosted Python tests skipped the four optional Arrow cases; the local
installed-wheel run above supplies only the explicitly described macOS evidence.

Two local `cargo test -p innovate-tabular --test scenario_exports` compile
attempts were cancelled before any tests executed (exit 130), first to reuse the
build profile and then after finding the already-completed exact-source CI
receipt while local disk space was low. They are not passes. Their logs are
retained locally. Only this lane's finished, disposable Cargo target was cleaned;
the wheel, logs, environment and other writers' operations were preserved.

## Provider publication preflight and remaining gates

The current lock and the six provider manifests at Kairos revision `a1f62835`
show that `kairo-ecs-abm` and `kairo-ecs-des` also depend on
`kairo-ecs-state`, in addition to the five direct crates named in the older
Innovate publishing plan. Read-only crates.io API lookups returned HTTP 404 for
all six exact crate names on 16 November. This is a dated lookup, not proof of
permanent absence or registry entitlement. A crates.io publication plan must
account for the transitive state crate and reconcile the old provider baseline;
source qualification, release authority, actual publication and consumer pin
promotion remain separate. No provider files or pins were changed here.

The dependency-free repository-policy and development migration checks passed;
`check_migration.py --release` exited 1 with all 38 required obligations still
unqualified. Maintained recurring optional-Arrow CI, broader provider and
installed-platform acceptance, four historical manual scenario checks, hosted
documentation, offline-security runner evidence, empirical and scientific
qualification, and release acceptance remain open. No track or ledger status
was advanced.

## Scoped review and handoff

The scenario boundary, producer-facing tests and executed artifact were
reviewed against this packet's explicit outcome, order, nested-JSON, recovery
and optional-interchange requirements. The existing tests cover both positive
and negative outcomes and all four extra-dependent round trips. No new source
defect was established in this bounded review; no source fix is claimed. The
review does not cover the whole historical track or constitute scientific
sign-off. Review caught and corrected two draft checksum transcription errors;
the recorded artifact and log hashes were then compared with the retained files.
The existing integration coordinator owns acceptance of this receipt, shared CI,
the publishing-plan correction and any eventual archive decision.

## Kairos source-package preflight — 16 November 2026

The provider checkout was clean at
`a1f6283575ad26918230adc122a99b5c08fc4da3` before and after this read-only
source inspection. Its Cargo.lock SHA-256 was
`6f0517d02ffb3555b410ff2ae97892b8c639341785c65b5ae3864dbb6374bde7`.
Artifacts and temporary registry data were directed to this Innovate lane's
own `.alignment-output/kairos-target`, not the provider checkout.

With Cargo/rustc 1.99.1, `CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0
CARGO_PROFILE_DEV_DEBUG=0`, `cargo package --locked --offline` selected all six
packages together: `kairo-ecs-types`, `kairo-ecs-rng`, `kairo-ecs-core`,
`kairo-ecs-state`, `kairo-ecs-abm` and `kairo-ecs-des`. All six archives were
created and verified by Cargo, exit **0**, using Cargo's temporary local
registry for the unpublished inter-crate dependencies. The log SHA-256 is
`514b3d5f169b40659ea950c432d696e1293bbf7fdb9532ba65193f59efcfedc2`.
This corrects any implication that the six cannot be prepared together locally:
it does not establish public registry availability, publication authority or an
accepted installed Innovate consumer at published versions.

Packaging `kairo-ecs-core` individually failed with exit **101** both offline
and after an explicit online index refresh: its `kairo-ecs-types` dependency
was not found. The offline attempt alone would not establish registry absence;
the online result and the six dated HTTP 404 observations above are separate
read-only evidence. No registry write or retry of a mutation occurred.

| Verified local archive | SHA-256 |
| --- | --- |
| `kairo-ecs-types-0.0.0.crate` | `4cf6fdaa5bec97d8573e053305924e93d3703226cd921a274f8ad30b58f25aa8` |
| `kairo-ecs-rng-0.0.0.crate` | `5ef65683160cf811e3bf3118fc987bb30f1ac02d9e568184a98936a2185c685a` |
| `kairo-ecs-core-0.0.0.crate` | `8993112372d72303541005450b21e2efc4d6483459a5496e03709c700bbaa7c6` |
| `kairo-ecs-state-0.0.0.crate` | `8f32854e355fa13f32b84ca72a997fe07f8c908a2326b38668d8d5c1315d0798` |
| `kairo-ecs-abm-0.1.0.crate` | `71a63ad3f1a1d4724051a4b8b49b0cb5ddc9632c9676a9cb85c1a29a7543da6d` |
| `kairo-ecs-des-0.1.0.crate` | `516c9384537093f0a1d19d63d4ddd55a2f1da2986ec30015933f97af0c879873` |

Archive inspection found that each normalized manifest declares
`Apache-2.0 OR MIT`, but none of the six archives contains license text. The
inspection manifest SHA-256 is
`54977867a266d7150c71523cbc42718db5467c89dd30ac8a5cc27c9d153cf5f0`.
This is a source-distribution licensing gap against the user's project policy;
it is not a claim that crates.io rejected those archives.

A separate synthetic probe unpacked the types archive, added exact copies of
the existing provider `LICENSE-APACHE` and `LICENSE-MIT` files, and repackaged
and verified it offline. The resulting archive SHA-256 is
`c68aca229fc200ed91011d2ba316dbf3265dd721fc29f4f7d4904dcef470cd4c`;
the two packaged license texts matched the provider source hashes
`2191d05c6ee7c145480916b745bd020484adb61653be943c43cff10bc22927a1` and
`508a77d2e7b51d98adeed32648ad124b7b30241a8e70b2e72c99f92d8e5874d1`.
This probe is not a change to the provider, proof for the other five crates, or
a licensing decision. Its first attempt failed because it was nested inside the
Innovate workspace; the second failed because an extracted `Cargo.toml.orig`
is reserved by Cargo. Moving the probe outside the workspace and retaining that
reserved file outside the probe package produced the successful third result.
All three logs are retained locally; failed attempts are not counted as passes.

A concrete provider-owner follow-up is to reconcile the declared terms and
provenance, include the appropriate complete license/notice texts in each of
the six source packages without removing inherited notices, and repeat archive
inspection and verified multi-package construction on the resulting exact
provider revision. The provider integrator retains those source paths, release
and publication gates. The six unmodified local archives and the synthetic
probe are retained under `.alignment-output/`; only this lane's disposable
provider build target was cleaned after the archives were copied.

## Source movement and review disposition

At 20:45 AEST on 16 November, Innovate `main` was observed at
`18c467e18b71d972060365c68865aa405a69949c`. A read-only GitHub comparison from
`69b67481` to that revision reported one added commit and one changed file:
`.github/workflows/renovate-config.yml`. The wheel, lockfiles, scenario tests
and provider evidence above remain tied to `69b67481`; the observed difference
does not change those tested runtime inputs. Because the release source digest
also includes workflows, this is not an exact-head release receipt or a claim
that the newer revision's checks passed. Recheck the comparison at integration.

The bounded implementation review is **partial** at track level: the scenario
and provider-package evidence above is source- and artifact-specific, while the
full track's 38 scientific obligations and other named gates remain open. The
provider archive license omission is an actionable handoff, and the synthetic
probe is not an integrated fix. No archive, release, publication, external
registration or scientific acceptance is supported by this receipt.

## Expanded installed-consumer and coverage review

Using the same identified wheel, selected environment and outside-checkout
copy, `python -I -m pytest -c /dev/null --rootdir TEMP
 tests/native/test_python_consumer.py -q -ra` completed with **135 passed and
one skipped**. The live OECD endpoint test was skipped because its explicit
capability switch was unset; it is not a pass. The log SHA-256 is
`d2f093a966af7667e13976863f251af50268db79f34b751626973f08818651b9`.
All 28 copied fixture files matched the checkout; the local identity manifest
SHA-256 is `f481ce8ec2c26c8b432c78483974842aa5d9f35d25a278f215740bb96c648e8c`.
This expands the selected consumer run above; it is not a clean minimal install,
other-platform proof or empirical validation.

The exact-source hosted [coverage run 43844964696](https://github.com/edithatogo/innovate/actions/runs/43844964696)
passed its configured aggregate 80% Rust line floor. Its actual LLVM report
measured **87.89%** total line coverage, **30.46%** for
`innovate-ffi/src/lib.rs` and **72.81%** for `innovate-tabular/src/lib.rs`;
branch coverage was not measured in that report. These module-wide measurements
are not a new-code coverage calculation, and a green aggregate floor does not
establish the separate critical-module, branch, mutation or release thresholds.
The existing native/quality owner must assess and close those gaps on the
candidate being promoted; this receipt does not modify shared CI or tests owned
by the concurrent frontier work.
