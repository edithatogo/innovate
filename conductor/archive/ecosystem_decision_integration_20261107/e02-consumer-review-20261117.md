# E02 installed-consumer review

- Writer: chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-e02-consumer-review/innovate` (app-managed).
- Branch: `codex/innovate-e02-consumer-review-20261117`.
- Base: `cc2e4da4af9c848043b31f1191c9d96212048276` (main at selection).
- Allowed paths: `tests/integration/test_voiage_handoff.py` and this lane-specific handoff. The repository integrator retains shared schemas, manifests, track registry, pins, promotion and hosted checks.
- Native service/object scope: none. Next operation: hand the bounded source packet and its evidence to the existing integrator.

The registry's archived label does not establish completion: the existing plan
still records E02 as partial and E04 as open. No lifecycle state is advanced by
this packet.

## Consumer and provider review

The previous E02 test only exercised its own local reference calculation; it did
not import Voiage. The revised test retains that independent reference and adds
an actual installed Voiage adapter/native-extension check. It verifies the 2.5
EVPI oracle, strategy and joint-draw labels, and rejection of an unsupported
schema version, invalid fit, unmapped prescription units and mispaired draws.
When Voiage is absent, only the provider test is explicitly skipped and E02
remains unqualified; an installed but incomplete provider must fail.

The Voiage-side fix is in the separate standard Git worktree
`/Users/doughnut/.codex/worktrees/voiage-e02-schema-version/voiage`, branch
`codex/voiage-e02-schema-version-20261117`, based on merged Voiage
`f5f302dc28981609369a2c5fdd5fe252b8f855a7` (PR #1340). The local candidate
commit is `3be50601acb77ecea95600a57acaf7bb1467618f`; it is not yet merged or
released. It validates the supported schema version, labels, scaling metadata
and finite net benefits.
The detailed provider review and remaining gates are in its lane-specific
`conductor/tracks/scientific_ecosystem_alignment_20261029/e02-schema-version-handoff-20261117.md`.

## Focused evidence

- The selected repo-local interpreter reported Python 3.15.2; Polars 2.1.0,
  PyArrow 26.0.1 and NumPy 2.5.5 were installed in this consumer environment.
  `uv pip check` passed.
- Red: starting with the local candidate wheel's environment, its adapter
  module was temporarily replaced with the exact Voiage `f5f302dc` module
  (SHA-256 `fb88388e991f219bad7cb3c766f9ef7b59f481488ccebeb04d50f78641b7c4d8`).
  `.venv/bin/python -m pytest tests/integration/test_voiage_handoff.py -q`
  produced one pass and one failure: unsupported schema version 2.0 was
  accepted. This was a reconstructed baseline module alongside the candidate's
  unchanged native extension, not a claim about a released wheel.
- Green: reinstalling the Voiage candidate wheel restored its adapter, whose
  SHA-256 `55c286aaafef1952d10407d9d4909975ff32bcf88dab5dc60d9abd81eb9b043a`
  matched the reviewed Voiage source. The failed-test rerun passed, followed by
  both focused consumer tests passing. Wheel SHA-256:
  `0859daa9571396cf385771e955f7107a58971948289c550442aeb8a44b6591d8`.
- A separate repo-local Python 3.15.2 environment without Voiage reported
  **1 passed, 1 skipped** with the stated optional-provider reason. The skip is
  not counted as provider evidence.
- Focused Ruff checks and format verification passed. The dependency-free
  `scripts/check_repository_policy.py` reported repository and local-file
  policy PASS; live settings were not checked.
- The provider's installed candidate passed **47 focused tests**. Its separate
  isolated probe used an earlier hash-bound Innovate native wheel and the new
  Voiage wheel: native scenarios and Arrow output yielded Voiage EVPI
  `5.641720719927868` versus independent analytic `5.6417207199278705`.
  The probe makes a synthetic utility assumption and assumes `fit_status` for
  forward scenarios; it is not validation of an empirical fit.

The Innovate test patch over the recorded base has SHA-256
`e4373fb372cb17cb04ad8f3f607a017f8c5f62ad63b1a5ed2583e107b0b24665`.

## Upstream R04 correction

Review of the joint-draw prerequisite found that `decode_joint_draws` accepted
later Arrow rows with inconsistent or missing schema/dependence labels, silently
retaining only the first row's metadata. The separate app-managed worktree
`/Users/doughnut/.codex/worktrees/innovate-r04-draw-metadata/innovate` contains
candidate commit `15221370b7cae83bb55cb015c088a5f1177a9bf8`, which rejects
these cases. All **26** `innovate-tabular` integration tests passed, including
valid and malformed IPC files and streams. Its lane-specific receipt is
`conductor/archive/rust_core_convergence_20261107/r04-draw-metadata-review-20261117.md`.
This candidate remains unmerged and has not been included in the earlier
Innovate wheel used for the synthetic E02 probe.

Strict clippy on that candidate stopped in unchanged `innovate-core` code at
`bayesian.rs:946`, `models/competition.rs:72` and `models/norton_bass.rs:15`.
The competition fix is available on this chat's separate frontier branch; the
remaining findings are not waived. No exact-head hosted gate is claimed.

## Still open

The source contract does not yet require a structured valuation mapping or
fit/product/region/time provenance; a `net_benefit` label is not evidence that
raw counts were valued. A provider revision and exact artifact must be accepted
and pinned by the integrator before E02 can close. The test-local reference and
the synthetic cross-package probe do not replace that contract or scientific
acceptance. The provider's full tox gate was not launched because the normal
resource guard found less than 2 GiB free on the shared SSD. Hosted checks,
full integration/release gates and promotion for these new patches remain open.

E04 depends on accepted E02. Current `vop_poc_nz` main requires Python below
3.15 and older Arrow/Polars than the selected provider; its dependency PRs #81
and #83 remain open with failed checks. No perspective/equity provider
qualification or current-source consumer migration is claimed here.
