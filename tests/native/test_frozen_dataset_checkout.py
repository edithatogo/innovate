"""Verify byte-addressed tutorial inputs survive checkout conversion."""

import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATASET_PATH = pathlib.Path("docs/datasets/wdi-aus-internet-20261116")
DATASET = ROOT / DATASET_PATH


class FrozenDatasetCheckoutTests(unittest.TestCase):
    """Exercise exact dataset bytes under common Git checkout settings."""

    def test_autocrlf_checkout_preserves_each_frozen_digest(self):
        """Compare both manifest-bound files after each checkout mode."""
        manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
        expected = manifest["files"]
        self.assertEqual(set(expected), {"raw.json", "observations.csv"})
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((DATASET / name).read_bytes()).hexdigest(), digest, name)

        with tempfile.TemporaryDirectory(prefix="innovate-doc-checkout-") as tmp:
            base = pathlib.Path(tmp)
            repo = base / "repo"
            repo.mkdir()
            attributes = base / "empty-global-attributes"
            attributes.write_text("", encoding="utf-8")
            subprocess.run(["git", "init", "--quiet", str(repo)], check=True, capture_output=True, timeout=30)
            destination = repo / DATASET_PATH
            destination.mkdir(parents=True)
            for name in expected:
                shutil.copyfile(DATASET / name, destination / name)
            local_attributes = DATASET / ".gitattributes"
            if local_attributes.exists():
                shutil.copyfile(local_attributes, destination / ".gitattributes")

            def git(autocrlf, *args):
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(repo),
                        "-c",
                        f"core.attributesFile={attributes.as_posix()}",
                        "-c",
                        f"core.autocrlf={autocrlf}",
                        "-c",
                        "core.safecrlf=false",
                        *args,
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )

            git("false", "add", "--", DATASET_PATH.as_posix())
            for autocrlf in ("false", "true"):
                for name in expected:
                    (destination / name).unlink()
                git(autocrlf, "checkout", "--", *((DATASET_PATH / name).as_posix() for name in expected))
                for name, digest in expected.items():
                    with self.subTest(autocrlf=autocrlf, name=name):
                        self.assertEqual(hashlib.sha256((destination / name).read_bytes()).hexdigest(), digest)
