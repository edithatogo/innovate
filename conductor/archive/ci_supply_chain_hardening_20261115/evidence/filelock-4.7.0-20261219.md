# Filelock dependency qualification — 19 December 2026

## Source and bounded scope

This local candidate starts at Innovate main
`bf6a8fd30e2f71b31d9797f9450f3d2a160e2b24`, in the isolated checkout
`/workspace/scratch/ec4bec297acc/innovate-filelock` on local branch
`fix/filelock-security-20261219`. The receiving integrator owns existing
[PR #757](https://github.com/edithatogo/innovate/pull/757). No remote branch,
pull request, alert disposition or repository setting was changed by this
qualification work.

The source change is restricted to `uv.lock`: filelock 4.2.9 becomes 4.7.0,
with its matching registry wheel and source archive metadata. Native uv
resolution changed three lines. Parsing both locks confirmed that all 100
other package records and all top-level fields remain identical. No project
manifest, Rust lock or documentation lock was changed. This receipt is the
only accompanying evidence file; the receiving integrator records reception
and hosted results in the owning plan.

## Registry constraints and release choice

Public registry metadata was retrieved on 19 December 2026 through validated
HTTPS. The relevant requirements are:

| Package | Filelock requirement or Python support |
| --- | --- |
| [Virtualenv 21.15.5](https://pypi.org/pypi/virtualenv/21.15.5/json) | `filelock>=3.24.2,<5` when Python is at least 3.10 |
| [Python-discovery 1.9.4](https://pypi.org/pypi/python-discovery/1.9.4/json) | `filelock>=3.16.1` |
| [CacheControl 0.14.4](https://pypi.org/pypi/cachecontrol/0.14.4/json) | `filelock>=3.8.0` for its `filecache` extra |
| [Filelock 4.7.0](https://pypi.org/pypi/filelock/4.7.0/json) | Python `>=3.11`; no declared dependencies; neither distribution yanked |
| [Filelock 4.3.3](https://pypi.org/pypi/filelock/4.3.3/json) | Python `>=3.11`; no declared dependencies; neither distribution yanked |

Innovate requires Python `>=3.15.2,<3.16`. These current constraints permit
4.7.0, and the native resolver selected it without another package change.
The observed historical Dependabot incompatibility message is not reproduced
by this resolution; its original cause is not established here.

The [4.7.0 release](https://github.com/tox-dev/filelock/releases/tag/4.7.0)
was published on 18 December 2026. Its release notes include stronger Windows
permissions for newly created soft-lock files and a Python 3.15 shutdown fix.
Using the current compatible release also includes intervening fixes after
the older 4.3.0 bot proposal. The shared Renovate configuration already exempts
vulnerability updates from its normal minimum release age; this change does
not alter release-age settings or add an override.

Filelock 4.7.0 registry artifact identities:

- Wheel `filelock-4.7.0-py3-none-any.whl`: SHA-256
  `4683ff145006a0a568ae9ebcacedab5b7c36974ff1852beb8d24eb543b68769b`;
  250,968 bytes; uploaded `2026-12-18T23:46:03.958247Z`.
- Source archive `filelock-4.7.0.tar.gz`: SHA-256
  `e8bd243a446fc6d5b72beaf66ea9c8fe861b9c9282cd22866c41e9899182c076`;
  776,112 bytes; uploaded `2026-12-18T23:46:05.467336Z`.

## Actual local commands and results

Environment: Linux x86-64, uv 0.13.15, native CPython 3.15.2. Commands ran from
the isolated checkout. The installed project and Rust scientific extension
were not built by these dependency checks.

```sh
uv lock --check --python 3.15.2 --no-python-downloads
uv lock --upgrade-package filelock==4.7.0 --python 3.15.2 --no-python-downloads
uv lock --check --python 3.15.2 --no-python-downloads
git diff --check
/home/agent/.local/share/uv/python/cpython-3.15-linux-x86_64-gnu/bin/python3.15 scripts/check_repository_policy.py
UV_PROJECT_ENVIRONMENT=.venv-native uv sync --locked --no-install-project --python 3.15.2 --no-python-downloads --link-mode symlink
uv pip check --python .venv-native/bin/python
.venv-native/bin/nox --list --json
.venv-native/bin/pre-commit --version
```

All listed commands exited zero. Baseline, update and final lock checks
resolved 101 packages. The update reported only `filelock v4.2.9 -> v4.7.0`.
It emitted three warnings normalizing pre-existing registry version specifiers
from `>=3.6.*` to `>=3.6`; no corresponding unrelated lock change occurred.
Repository policy and local files passed; live settings were explicitly not
checked. The frozen installation installed 98 packages, and `uv pip check`
reported that all 98 were compatible. Nox listed the repository sessions;
pre-commit reported 4.7.0. Listing those commands is not execution of their
full sessions or hooks.

Two preliminary installation attempts exposed executor limitations. Adding
`--no-build` prevented installation because existing PyYAML 6.0.3 has no
matching CPython 3.15 wheel. Repeating the frozen command with builds allowed
successfully built PyYAML but exhausted available disk while copying
basedpyright. The newly created partial environment was removed, preserving
shared caches and other worktrees. The listed successful command used uv's
cache symlink mode to avoid duplicate data. Neither failed preliminary
attempt is a passing check or a filelock incompatibility finding.

The following ordinary consumer smoke command also exited zero. It used
private temporary files, performed no vulnerability reproduction and made
no external network request:

```sh
.venv-native/bin/python - <<'PY'
import importlib.metadata as metadata
import json, subprocess, sys, tempfile
from pathlib import Path
from filelock import FileLock, Timeout
from cachecontrol.caches import FileCache

assert sys.version_info[:3] == (3, 15, 2), sys.version
assert metadata.version('filelock') == '4.7.0'
with tempfile.TemporaryDirectory(prefix='innovate-filelock-compat-') as root:
    folder = Path(root)
    first = FileLock(folder / 'ordinary.lock')
    second = FileLock(folder / 'ordinary.lock')
    with first:
        assert first.is_locked
        try:
            second.acquire(timeout=0)
        except Timeout:
            pass
        else:
            raise AssertionError('two independent exclusive lock instances acquired simultaneously')
    with second:
        assert second.is_locked
    cache = FileCache(str(folder / 'cache'))
    cache.set('ordinary-key', b'ordinary-cache-value')
    assert cache.get('ordinary-key') == b'ordinary-cache-value'
    cache.delete('ordinary-key')
    assert cache.get('ordinary-key') is None
    subprocess.run([
        sys.executable, '-m', 'virtualenv', '--no-seed', '--no-download',
        '--app-data', str(folder / 'virtualenv-data'), '--python',
        sys.executable, str(folder / 'created-env'),
    ], check=True)
    result = subprocess.check_output([
        str(folder / 'created-env' / 'bin' / 'python'), '-c',
        'import sys; print(".".join(map(str,sys.version_info[:3])))',
    ], text=True).strip()
    assert result == '3.15.2', result
print(json.dumps({
    'python': sys.version.split()[0],
    'versions': {name: metadata.version(name) for name in (
        'filelock', 'cachecontrol', 'python-discovery', 'virtualenv', 'nox', 'pre-commit'
    )},
    'passed': [
        'ordinary exclusive lock contention and release',
        'CacheControl file-cache round trip and deletion',
        'virtualenv no-download no-seed CPython3.15.2 creation',
    ],
}, indent=2))
PY
```

The created environment reported CPython 3.15.2. Installed versions were
filelock 4.7.0, CacheControl 0.14.4, python-discovery 1.9.4, virtualenv 21.15.5,
Nox 2026.10.20 and pre-commit 4.7.0. Lock contention/release, file-cache
round trip/deletion and virtualenv interpreter creation all passed.

## Candidate identity and limits

- Base `uv.lock` SHA-256:
  `34f344710197c9e11a98505fce5a568c09d9921198205fce9ef440b78a5e6d0f`.
- Candidate `uv.lock`: 184,135 bytes; Git blob
  `d1bd6f23e5f4736a072eca3312c4fa06ad1afe3a`; SHA-256
  `f33f6a2dc01ea8891ec6484ab031bb1a2dfb9bd49094785fd182bd1bc19d1e62`.

The lock identity was unchanged after installation and focused checks. These
results qualify the bounded local Python dependency change. They do not
establish Windows or macOS behavior, scientific validity, release acceptance,
completion of full Nox sessions, or closure of a GitHub alert. Required hosted
checks must run on the actual receiving source and normal protection must
remain enforced. Existing PR #808 owns the separate Rust dependency migration;
its work and all historical evidence locks remain outside this candidate.

### Receiving baseline refresh — 19 December 2026

After the local qualification above, main advanced through PR #808 to
`63b395c477ebec71dafe1d16397ae518a6cf8bfc`. Its changes do not intersect the
three filelock candidate files. Those files were preserved and reapplied on
local branch `fix/filelock-security-main63-20261219` at that receiving base;
the filelock lock identity remains unchanged. No dependency or runtime checks
were rerun during this refresh: the preceding results remain evidence for
the original `bf6a8fd3` qualification. Required hosted checks must qualify
the actual receiving source, including the now-merged #808 changes.
