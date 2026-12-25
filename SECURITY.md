# Security Policy

## Development and support scope

Active development is the Rust-native 0.7 prerelease line on `main`; the package
manifests record its exact version. It is undergoing scientific and distribution
qualification and is not a claim of stable-release or production readiness.
See [README.md](README.md), the [migration ledger](migration-ledger.json) and
[release gates](conductor/release-gates-20261107.md).

Historical release records remain available for provenance. This development
branch does not establish a current security-support or backport commitment for
every earlier release. Report the exact affected version or commit so the
maintainer can assess exposure and any required backport.

## Reporting a Vulnerability

**Please do NOT report security vulnerabilities through public GitHub issues.**

Instead, please report them via email to [dylan.mordaunt@vuw.ac.nz](mailto:dylan.mordaunt@vuw.ac.nz).

You should receive a response within 48 hours. If for some reason you do not, please follow up via email to ensure we received your original message.

Please include the following information in your report:

- Type of issue (e.g., buffer overflow, SQL injection, cross-site scripting, etc.)
- Full paths of source file(s) related to the manifestation of the issue
- The location of the affected source code (tag/branch/commit or direct URL)
- Any special configuration required to reproduce the issue
- Step-by-step instructions to reproduce the issue
- Proof-of-concept or exploit code (if possible)
- Impact of the issue, including how an attacker could exploit it

## Preferred Languages

We prefer all communications to be in English.

## Configured security controls

The P0 Grype rollout adds advisory resolved-dependency checks and Critical gates
before the existing Python, crates.io and binding publication steps. The shared
action is pinned to an immutable commit. Scanner, database, inventory and
evidence failures block both modes; existing cargo-audit, cargo-deny, privacy and
scientific checks remain required.

Python publication inventories the exact normalized wheel's embedded Cargo SBOM
and its frozen installed Python runtime graph. The extraction helper refuses
missing, ambiguous or non-Cargo embedded documents without modifying the wheel.
Publication receipts bind both inventories and the exact wheel/sdist hashes.
Crates publication separately inventories the root and validated vendor locks;
the advisory lane also covers the games workspace. These are source/package
dependency inventories, not complete platform-native or operating-system scans.

Scan evidence and caller-owned subject receipts are retained on failure. The
scheduled advisory lane currently monitors resolved source dependencies: this
prerelease branch has no qualified retained release SBOM to rescan. Immutable
released-asset monitoring remains pending that first qualified release; a
fresh source inventory must not be described as evidence about published bytes.
The migration ledger and the explicit binding release-readiness hold remain
unchanged. No clean scan closes the outstanding scientific release obligations.

[Security and Quality](.github/workflows/security-quality.yml) runs on pull
requests and pushes targeting `main` or `work`, a weekly schedule and manual
dispatch. It configures dependency review for pull requests, a RustSec audit of
`Cargo.lock`, Gitleaks history scanning, workflow/policy lint and Python binding
checks including Bandit. Bandit checks source code; it is not a dependency
vulnerability audit. Installing `pip-audit` as a development tool does not prove
that an audit has run.

The separate [Privacy and secrets](.github/workflows/privacy-secrets.yml) workflow
uses the pinned shared Presidio/Gitleaks action. [OpenSSF
Scorecard](.github/workflows/scorecard.yml) records repository posture. These
workflow definitions describe configured controls; only completed runs on the
relevant source establish their outcomes.

The [offline AI security check](.github/workflows/offline-ai-security.yml)
uses the pinned scanner image in Apple Container on local Linux x86-64.
The scanner has no network access and mounts the source and policy read-only.
A job-specific GitHub Actions runner verifies the scan receipt for its run,
attempt and source. It checks the image inventory, all-layer advisory report
and Wolfi disposition. Unresolved findings fail the check.

Python dependencies use `uv.lock`, Rust uses `Cargo.lock` with explicit upstream
revisions, and documentation dependencies use the documentation workspace lock.
The hosted Renovate app owns scheduled version updates through
[its repository configuration](.github/renovate.json). Confirm an active Renovate
dashboard or update pull request before retiring a Dependabot version-update
schedule. Dependabot alerts and security-update settings are separate GitHub
controls and must be verified independently.

Required automated checks gate routine merges. Keep zero mandatory human,
code-owner or team approvals and retain owner recovery for this solo-maintainer
repository. Do not weaken checks, grant bots broad bypasses or treat a missing
check as successful. See [AGENTS.md](AGENTS.md) for ownership and execution rules.

Run `python scripts/check_repository_policy.py` from the repository root for the
dependency-free policy/drift check. Its result is scoped to the checks reported;
it does not establish live enforcement, scanner success, external coverage
delivery or scientific release acceptance. [CONTRIBUTING.md](CONTRIBUTING.md)
lists the separate development and migration gates.
