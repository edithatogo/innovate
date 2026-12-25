"""Exercise the I07 workflow shell against inert tools and restored cache state."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STEP = "Verify the I07 UOGTO pricing commitment"


def replay_script() -> str:
    """Read the actual plain-name workflow step without a YAML dependency."""
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    section = workflow.split(f"      - name: {STEP}\n", 1)[1]
    section = section.split("\n      - ", 1)[0] + "\n"
    if "continue-on-error:" in section:
        raise AssertionError("The I07 verifier must propagate failures")
    match = re.search(r"^        run: \|\n((?:          .*\n|\n)+)", section, re.MULTILINE)
    if match is None:
        raise AssertionError("Missing I07 shell block")
    return textwrap.dedent(match.group(1))


STUB = r"""import json
import os
from pathlib import Path
import shutil
import sys

name, args = Path(sys.argv[0]).name, sys.argv[1:]
with open(os.environ["COMMAND_LOG"], "a", encoding="utf-8") as handle:
    handle.write(json.dumps([name, args, os.environ.get("CARGO_TARGET_DIR")]) + "\n")
if name == "uv" and args[0] == "venv":
    destination = Path(args[-1])
    if destination.exists():
        print(f"A directory already exists at: {destination}", file=sys.stderr)
        raise SystemExit(2)
    interpreter = destination / "bin/python"
    interpreter.parent.mkdir(parents=True)
    shutil.copyfile(__file__, interpreter)
    interpreter.chmod(0o700)
elif name == "uv" and args[:2] == ["pip", "install"]:
    pass
elif name == "python" and args[:2] == ["-I", "-c"]:
    pass
elif name == "python" and Path(args[1]).name == "interchange.py":
    Path(args[-1]).mkdir(parents=True)
elif name == "cargo":
    solver = Path(os.environ["CARGO_TARGET_DIR"]) / "release/examples/solve"
    solver.parent.mkdir(parents=True)
    solver.write_text("inert solver placeholder", encoding="utf-8")
elif name == "python" and Path(args[1]).name == "verify_price_commitment.py":
    assert Path(args[-3]).is_dir()
    assert Path(args[-2]).is_file()
    Path(args[-1]).write_text("inert shell-harness receipt", encoding="utf-8")
else:
    raise SystemExit(f"Unexpected inert command: {name} {args}")
"""


@unittest.skipUnless(os.name == "posix", "The I07 workflow step runs on Ubuntu")
class I07ReplayIsolationTests(unittest.TestCase):
    def check_replay(self, *, restored_cache: bool) -> None:
        with tempfile.TemporaryDirectory(prefix="i07-shell-") as directory:
            root = Path(directory)
            replay = root / "target/i07"
            provider = replay / "provider"
            provider.mkdir(parents=True)
            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            (root / ".python-version").write_text("3.15.2\n", encoding="utf-8")
            sentinels = [replay / part / "cached-sentinel" for part in ("python", "ontology")]
            if restored_cache:
                for sentinel in sentinels:
                    sentinel.parent.mkdir()
                    sentinel.write_bytes(b"preserve restored cache\n")
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name in ("uv", "cargo"):
                executable = bin_dir / name
                executable.write_text(f"#!{sys.executable} -S\n{STUB}", encoding="utf-8")
                executable.chmod(0o700)
            for name in ("cat", "mktemp"):
                executable = shutil.which(name)
                self.assertIsNotNone(executable, f"Required shell utility: {name}")
                (bin_dir / name).symlink_to(executable)
            log = root / "commands.jsonl"
            result = subprocess.run(
                ["/bin/bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", replay_script()],
                cwd=root,
                env={"PATH": str(bin_dir), "RUNNER_TEMP": str(runner_temp), "COMMAND_LOG": str(log)},
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if restored_cache:
                for sentinel in sentinels:
                    self.assertEqual(sentinel.read_bytes(), b"preserve restored cache\n")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            commands = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row[0] for row in commands], ["uv", "python", "uv", "python", "cargo", "python"])
            venv, assertion, install, stage, build, verify = [row[1] for row in commands]
            self.assertEqual(venv[:3], ["venv", "--python", "3.15.2"])
            self.assertEqual(assertion, ["-I", "-c", "import sys; assert sys.version_info[:3] == (3, 15, 2)"])
            self.assertEqual(
                install,
                [
                    "pip", "install", "--python", f"{venv[-1]}/bin/python", "--require-hashes",
                    "--only-binary", ":all:", "-r", str(provider / "verification/uogto_interchange/requirements.txt"),
                ],
            )
            self.assertEqual(
                stage[:4],
                ["-I", str(provider / "verification/uogto_interchange/interchange.py"), "stage", "--ontology-dir"],
            )
            self.assertEqual(
                build,
                [
                    "build", "--release", "--locked", "--manifest-path", str(provider / "crates/paignia-io/Cargo.toml"),
                    "--example", "solve", "-j", "2",
                ],
            )
            self.assertEqual(commands[4][2], str(replay / "target"))
            self.assertEqual(
                verify,
                [
                    "-I", "specs/ecosystem/uogto/verify_price_commitment.py", str(provider), stage[-1],
                    str(replay / "target/release/examples/solve"), str(replay / "receipt.json"),
                ],
            )
            self.assertEqual((replay / "receipt.json").read_text(encoding="utf-8"), "inert shell-harness receipt")
            if restored_cache:
                self.assertTrue(Path(venv[-1]).is_relative_to(runner_temp))
                self.assertTrue(Path(stage[-1]).is_relative_to(runner_temp))

    def test_fresh_checkout_keeps_verifier_arguments(self) -> None:
        self.check_replay(restored_cache=False)

    def test_restored_cache_does_not_collide_with_replay_scratch(self) -> None:
        self.check_replay(restored_cache=True)


if __name__ == "__main__":
    unittest.main()
