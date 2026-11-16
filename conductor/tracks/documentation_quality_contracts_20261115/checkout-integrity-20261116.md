# Documentation dataset checkout-integrity lane

- Owner: Codex chat `01a1e3d8-fb04-7010-a038-2a5478662a5d`.
- Worktree: `/Users/doughnut/.codex/worktrees/innovate-doc-dataset-checkout/innovate`.
- Branch: `codex/innovate-doc-dataset-checkout`; base is the exact PR #659 head `178779bd21d7fdde2fe4f6b8179444b72a4bc6d1`.
- Bounded issue: preserve the already-hashed public tutorial dataset bytes under Git checkout line-ending conversion. Allowed files: this lane handoff, `docs/datasets/wdi-aus-internet-20261116/.gitattributes`, and `tests/native/test_frozen_dataset_checkout.py`.
- No external/native object scope. PR #659 retains its existing owner and source files; root manifests, workflows, shared plans, registries and promotion remain with the integrator.
- Next operation: hand off this reviewed dataset-scoped fix and the retained diagnostics for exact-head integration and hosted qualification; documentation-track acceptance remains open.

## Windows byte-integrity finding and correction

The [PR #659 Windows native job](https://github.com/edithatogo/innovate/actions/runs/43855079005/job/133257258207)
at `178779bd21d7fdde2fe4f6b8179444b72a4bc6d1` failed four public-data tests
with a checksum mismatch for `observations.csv`. A fifth catalogue test failed
separately. The job log did not record its Git line-ending configuration or the
actual checked-out CSV digest, so the checkout conversion is a reproduced
candidate cause, not a proven diagnosis of that runner.

The committed CSV is 575 bytes with 37 LF line endings and SHA-256
`f97f200073130ca82341ea41058cbcbeb3682e394ca377ceddefdf80d31e5e46`, matching
the dataset manifest. In a disposable Git repository with the same bytes and
no attributes file, `core.autocrlf=true` produced 612 bytes and SHA-256
`7b4760e535b1a7cf5b82a98c8d0c0d6eb553f94ba83c013f6ad4305cb4743361`.
The raw JSON's exact source digest already matches the manifest and contains no
newlines in this edition.

The added dataset-local `.gitattributes` sets `-text` for both byte-addressed
source files. It changes no dataset values, hashes, manifest, application code,
shared Git setting or workflow. The regression creates a separate temporary
Git repository and verifies exact manifest digests after checkouts with both
`core.autocrlf=false` and `true`, using only these two source files. It failed
on the converted CSV before the change and passed after it. A fresh hosted
Windows run on the integrated exact head is still required, including the
separate catalogue failure.

The catalogue failure has a distinct, reproducible mechanism. At this exact
head, `scripts/generate_learning_catalogue.py` writes its rendered JSON with
`Path.write_text` using default text newline handling, then `check=True`
compares the resulting bytes with UTF-8 encoded LF text. A repo-local Python
3.15.2 probe simulated the Windows write with `newline="\r\n"`: it produced
100 CRLF sequences and the immediately following check returned false. Writing
the same rendered UTF-8 bytes directly made the check return true. This probe
used the existing synthetic catalogue fixture and did not run on Windows.
The source owner can preserve the exact-byte contract by replacing the writer's
`output.write_text(rendered, encoding="utf-8")` with
`output.write_bytes(rendered.encode("utf-8"))`, then adding a Windows-newline
regression and running the existing catalogue suite and hosted Windows job.
That source file remains with PR #659's active owner; it is not changed here.

## Browser and security evidence from the existing run

The corrected-head [documentation run](https://github.com/edithatogo/innovate/actions/runs/43855078677)
executed all 164 browser cases: 163 passed and the mobile dark
`/innovate/native-migration/` case failed artifact identity for a request to
`/innovate/`. The native documentation examples job passed; deployment was
skipped because the build failed. This is not a browser or publication pass.

The retained browser-diagnostics ZIP matched the hosted artifact digest
`d5590c835c7b27aa4a22ffe2bbc2c61e074114c769113697d6e7be56054c8438`.
The build-evidence ZIP matched
`7b40971f4598363bfcf8cfba35d8397163fe58fc3106ec23749e1788078990f7`.
The failed request was a same-origin GET with `Sec-Purpose: prefetch`, status
200, and a trace-recorded response body size of 8,051 bytes; the trace's
captured decoded content was empty. The artifact's `index.html` SHA-256 was
`6dee159e60eb2f3f9a5a6742a12e6a7b437900692b7f35c7d4d6271adc8ef96a`.
Eight other recorded root responses had 39,526 bytes and that exact digest.
This narrows the failure to one prefetch capture, but does not establish whether
its cause was browser capture, transport or application behavior. Reproduce and
verify that request on the final head; do not silently exempt prefetches or
weaken the source/artifact identity, accessibility or resource checks.
Playwright's [Chromium response-body change](https://github.com/microsoft/playwright/pull/42124)
describes body eviction and prefetch handling; it does not establish that this
specific failure had the same cause.

The separate [PR #659 Secret Scan](https://github.com/edithatogo/innovate/actions/runs/43855079027/job/133257155326)
reported seven `generic-api-key` findings in
`evidence-20261116/artifact-after-baseline.json` at head `178779bd`. Without
printing candidate values, this lane verified that each flagged line is a
`source_files` path-to-SHA-256 entry and that each recorded hash equals its
corresponding Git blob at that exact commit. This supports a narrow false-positive
assessment for those seven findings. The separate
[Privacy and Secrets job](https://github.com/edithatogo/innovate/actions/runs/43855078751/job/133257154345)
also reports exactly those seven `generic-api-key` findings at the same file and
line numbers. Neither result establishes that other privacy or security checks
passed. Scanner policy and evidence remain unchanged.

The native-matrix failure propagates to the lint and unit-test aggregate
jobs; those aggregate failures do not independently identify a lint defect. The
[release-readiness job](https://github.com/edithatogo/innovate/actions/runs/43855078877/job/133257154660)
separately reports that scientific migration and acceptance remain incomplete.
The offline-security job remains queued. None is treated as passing here.

Separately, [PR #668's documentation build](https://github.com/edithatogo/innovate/actions/runs/43859150474/job/133271089818)
passed its 142/142 browser cases and its native examples job on that PR's
hosted merge tree. That result does not qualify PR #659's different 164-case tree.

## Verification and handoff

- Repo-local `.venv/bin/python` reported CPython 3.15.2. pytest 9.2.0 and Ruff
  0.17.5 were installed under constraints exported from the unchanged lock.
- The focused `uv run --locked --no-sync --python .venv/bin/python pytest tests/native/test_frozen_dataset_checkout.py -q`
  reported **1 passed** after the change; the same test had failed on the CSV
  under simulated CRLF conversion before it. Ruff format and lint passed.
- `git check-attr` reports `text: unset` for both exact dataset paths.
  `.venv/bin/python scripts/check_repository_policy.py` passed locally; live
  settings were not checked. `git diff --check` passed.
- Reviewed SHA-256: dataset `.gitattributes`
  `3058e80843eb97c2adcfa2d8f9d116e82516584d3c829a3183fdb5d445f4f184`;
  regression test `a7b83980c7068a556d52dc3850a0f3ef178e71a1ab9cf2d84efc976935c3beec`.

PR #659's owner and the shared integrator retain their assignments. Integrate
the scoped commit only after the exact-head preflight and reconcile its changes
with that lane. The shared registry currently calls the documentation track
archived even though the plan retains browser, language, human-reader and live
publication gates. Restore or retain an active registered route until those
requirements are evidenced; the current archive is not proof of completion.
No full native suite, hosted Windows pass, browser pass for PR #659, deployment,
human reader acceptance or completed-track claim is made by this lane.
