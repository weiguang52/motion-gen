"""Small integrity fixtures. Never open a model, dataset or live evaluation result."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1]/"baselines/r13/verify.py"
spec = importlib.util.spec_from_file_location("r13_verifier", PATH)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class TestLock(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.index = self.base/"release.sha256"
        self.file = self.base/"asset"
        self.file.write_bytes(b"abc")

    def pin(self, name="asset"):
        raw = f"{digest(b'abc')}  {name}\n".encode()
        self.index.write_bytes(raw)
        return dict(count=1, sha256=digest(raw))

    def test_approved_metadata(self):
        obj = json.loads(verify.verified_bytes(PATH.with_name("lock.json"), verify.LOCK_SHA))
        self.assertEqual(obj["default"], "A")
        self.assertEqual([obj["variants"][k]["seed"] for k in ("A", "B")], [20261213, 20261214])
        self.assertEqual(len({x[k] for x in obj["variants"].values() for k in ["adapter", "r6"]}), 4)
        self.assertEqual([obj["releases"][i]["count"] for i in ("r13", "r14")], [14260, 242])

    def test_missing_file(self):
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            verify.verify_list(self.index, self.pin("missing"), self.base)

    def test_substitution_same_size(self):
        pin = self.pin()
        verify.verify_list(self.index, pin, self.base)
        self.file.write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "changed file"):
            verify.verify_list(self.index, pin, self.base)

    def test_changed_index_rejected_before_following_paths(self):
        pin = self.pin()
        self.pin("does-not-exist")
        with self.assertRaisesRegex(ValueError, "changed manifest"):
            verify.verify_list(self.index, pin, self.base)

    def test_count_duplicate_and_traversal(self):
        data = f"{digest(b'abc')}  asset\n".encode()
        for bad in [data, data*2, b"no hash", data.replace(b"asset", b"../asset")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify.entries(bad, 2 if bad == data*2 or bad == data else 1)

    def test_absolute_path_only_for_legacy_data(self):
        pin = self.pin(str(verify.ORIGINAL/"asset"))
        with self.assertRaisesRegex(ValueError, "absolute"):
            verify.verify_list(self.index, pin, self.base)
        verify.verify_list(self.index, pin, self.base, relocate=self.base)
        with self.assertRaisesRegex(ValueError, "absolute"):
            verify.verify_list(self.index, self.pin("/outside/asset"), self.base, relocate=self.base)

    def test_independent_backup(self):
        copies = self.base/"copies"
        copies.mkdir()
        (copies/"asset").hardlink_to(self.file)
        pin = self.pin()
        with self.assertRaisesRegex(ValueError, "independent"):
            verify.verify_list(self.index, pin, copies, original=self.base)

    def test_extra_module_detected(self):
        hidden = self.base/"serve"
        hidden.mkdir()
        (hidden/"new.py").write_text("raise RuntimeError")
        with self.assertRaisesRegex(ValueError, "unexpected source"):
            verify.check_added_sources(self.base, ["serve"], set())
        verify.check_added_sources(self.base, ["serve"], {"serve/new.py"})

    def test_worktree_checked_against_git_blob(self):
        expected = hashlib.sha1(b"blob 3\0abc").hexdigest()
        listing = f"100644 blob {expected}\tasset\0".encode()
        with patch.object(verify, "git", return_value=listing):
            self.assertEqual(verify.tracked("base", [], self.base), 1)
            self.file.write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "source differs"):
                verify.tracked("base", [], self.base)
