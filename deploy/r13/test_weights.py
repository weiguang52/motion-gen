import tempfile
from pathlib import Path
import unittest

from weights import verify, restore


class AdapterTest(unittest.TestCase):
    def test_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "c720.npz"
            restore(target)
            restore(target)
            self.assertEqual(verify(), target.read_bytes())
            target.write_bytes(b"other")
            with self.assertRaises(ValueError):
                restore(target)
            self.assertEqual(target.read_bytes(), b"other")


if __name__ == "__main__":
    unittest.main()
