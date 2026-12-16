"""Exercise the actual command-line tools in disposable Git checkouts."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
TOOL = "scripts/maintain_release.py"
RUN = "revision/reproduce.py"
OLD = "scripts/verify_package.py"


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="RePert test ")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.repo = self.folder / "repo"
        for name in (TOOL, RUN, OLD):
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
        (self.repo / "metadata").mkdir()
        (self.repo / "README.md").write_bytes(b"original")
        (self.repo / "revision/data.csv").write_bytes(b"value\n1\n")
        self.data = [self.folder / f"Supplementary Data {i}.zip" for i in (1, 2)]
        for item in self.data:
            with zipfile.ZipFile(item, "w") as out:
                out.writestr("sample.csv", item.name)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.data}
        (self.repo / "revision/archives.json").write_text(json.dumps(hashes), encoding="utf8")
        self.git("init", "-q")
        self.git("add", ".")
        self.call(TOOL, "update")
        self.git("add", ".")

    def git(self, *args):
        subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=self.repo, check=True)

    def call(self, script, *args, fail=None):
        proc = subprocess.run([sys.executable, "-B", script, *args], cwd=self.repo,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if fail is None:
            self.assertEqual(proc.returncode, 0, proc.stdout)
        else:
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn(fail, proc.stdout)
        return proc.stdout

    def test_docs_only(self):
        core = (self.repo / "MANIFEST.csv").read_bytes()
        (self.repo / "README.md").write_bytes(b"new wording")
        self.call(RUN, "--verify-only")
        self.call(OLD)
        self.assertIn("Markdown changed", self.call(TOOL, "check"))
        self.call(TOOL, "pack", "../blocked.zip", fail="Stale metadata/DOCUMENTS.csv")
        self.assertFalse((self.folder / "blocked.zip").exists())
        self.call(TOOL, "update")
        self.assertEqual(core, (self.repo / "MANIFEST.csv").read_bytes())
        self.call(TOOL, "check", "--strict")

    def test_code_or_table_change(self):
        for name in (OLD, "revision/data.csv"):
            path = self.repo / name
            payload = path.read_bytes()
            path.write_bytes(payload[:-2] + b"2\n")
            self.call(RUN, "--verify-only", fail="Missing or changed file: " + name)
            path.write_bytes(payload)

    def test_incomplete_manifest(self):
        (self.repo / "MANIFEST.csv").write_bytes(b"path,bytes,sha256\n")
        self.call(RUN, "--verify-only", fail="Incomplete or duplicate")

    def test_attachments(self):
        self.call(RUN, "--check-data")
        self.data[0].unlink()
        self.data[1].write_bytes(b"changed")
        result = self.call(RUN, fail="Missing file")
        self.assertIn("SHA-256 mismatch", result)
        self.assertIn("DATA_ACCESS.md", result)
        self.assertFalse((self.folder / "replay").exists())

    def test_archive_scope_and_bytes(self):
        (self.repo / "untracked.txt").write_bytes(b"scratch")
        a, b = self.folder / "a.zip", self.folder / "b.zip"
        for path in (a, b):
            self.call(TOOL, "pack", path)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        with zipfile.ZipFile(a) as bundle:
            self.assertNotIn("RePert-code/untracked.txt", bundle.namelist())
            self.assertIn("RePert-code/README.md", bundle.namelist())
            self.assertIsNone(bundle.testzip())

    def test_link_to_untracked_file(self):
        (self.repo / "local.txt").write_bytes(b"scratch")
        (self.repo / "README.md").write_bytes(b"[details](local.txt)")
        self.call(TOOL, "check", fail="Broken documentation link")


if __name__ == "__main__":
    unittest.main()
