# JOSS draft PDF qualification lane

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-joss-pdf-review/innovate`.
- Branch: `codex/innovate-joss-pdf-qualification`; base is the exact draft
  PR #662 head `d36c33f6b4fb480828ddb9aae0121f3379667015`.
- Bounded task: execute and review the existing pinned draft-render pipeline in
  a separate local TeX environment, without modifying manuscript content.
- Allowed tracked paths: this lane handoff and a new, uniquely named evidence
  directory `evidence/joss-pdf-macos-20261116/` within this track. Runtime tools
  and temporary output are isolated from the source owner's environment.
- Native scope: no provider submission, archival request, journal contact,
  publication, or release. The PR owner retains the manuscript, renderer,
  existing evidence and track plan; the integrator retains shared promotion.
- Next operation: provide this isolated evidence packet for exact-head review
  and integration; the existing owner retains the shared plan and manuscript.

## Completed bounded checks

- GitHub CLI readback confirmed that parent #398 and children #399, #400 and
  #401 all belong to the **Research Registry and Archival Roadmap** project,
  with the three native parent-child edges intact. The
  [receipt](evidence/joss-pdf-macos-20261116/project-membership.json) records
  the observation, project item statuses and exact issue identities. This
  resolves the plan's project-visibility evidence gap at that observation time;
  it does not establish any provider outcome.
- [Public event evidence](evidence/joss-pdf-macos-20261116/public-history.json)
  identifies a public release event on 7 July 2025 and public pull-request
  events on 6 November 2025 and 6 May 2026, with source-hour archive and event
  fingerprints. The dates span about ten months and supplement the recorded
  Git history. Three sampled events do not prove uninterrupted public visibility,
  actual research use or a JOSS eligibility decision.
- The unchanged pinned renderer produced a four-page working-draft PDF on the
  exact PR head. Source integrity, BibTeX, official TeX, draft markers and PDF
  stages passed. The [visual review](evidence/joss-pdf-macos-20261116/visual-review.md)
  records the template placeholders and isolated final reference that still need
  attention on a final edition. This is not author, scientific, accessibility,
  editorial or submission acceptance.
- Main advanced to `b29a1d27f54fdd08d77881ee999772fceab7c03a` while this lane
  worked. Thirteen of the fourteen bound source files still match the draft
  snapshot; `rust/crates/innovate-tabular/src/lib.rs` differs by 36 added Rust
  documentation-comment lines from merged #668. See the
  [drift receipt](evidence/joss-pdf-macos-20261116/main-drift.json). The PR owner
  must assess that change against the claims and refresh the draft's source
  binding on the integrated head; this PDF applies only to the old edition.

The draft PDF and full uncompressed scratch artifacts are retained locally at
`/Volumes/PortableSSD/innovate-joss-pdf.vcCA7r/work/attempt-5/`. Retained
attempt receipts and losslessly compressed logs are in this lane's evidence
directory. The owner should update the shared plan/readiness record after
integration, preserving the independently pending release, research-use,
author-declaration and provider/editorial gates. No submission was made.

## Focused verification

The worktree-local `.venv-joss-pdf/bin/python` reported CPython 3.15.2. The
existing `scripts/check_joss_readiness.py --json` passed the source/edition
integrity check for the draft head; it expressly returned submission readiness
false. `scripts/check_registry_readiness.py --json` returned a valid pending
record, while `--require-complete --json` exited 1 for the three pending issues.
The repository policy and Conductor registry-hygiene checks passed within their
reported local scopes; live repository settings were not checked.

A focused evidence-consistency check parsed the project and public-history
receipts, checked all five compressed logs against the SHA-256 in their original
receipts, checked the successful PDF's bytes against its receipt, and checked
the main-drift summary. `git diff --cached --check` and a staged Gitleaks scan
with archive inspection passed. The track owner's unchanged native and renderer
test results are reused; no new full-suite or cross-platform result is claimed.
