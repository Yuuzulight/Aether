import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from package_release import package


class ReleaseTest(unittest.TestCase):
    def test_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = ["LICENSE", "NOTICE", "README.md", "THIRD_PARTY_NOTICES.md"]
            for name in docs:
                (root / name).write_bytes(name.encode())
            for suffix in ("", ".exe"):
                binary = root / ("fixture" + suffix)
                binary.write_bytes(b"\x00test\xff")
                expected = sorted(docs + ["bin/aether-cli" + suffix])
                for run in ("one", "two"):
                    out = root / (run + suffix)
                    package(binary, out, root)
                    self.assertEqual(sorted(p.relative_to(out).as_posix() for p in out.rglob("*")
                                            if p.is_file()), sorted(expected + ["SHA256SUMS.txt"]))
                    lines = []
                    for name in expected:
                        data = (binary if name.startswith("bin/") else root / name).read_bytes()
                        self.assertEqual((out / name).read_bytes(), data)
                        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
                    self.assertEqual((out / "SHA256SUMS.txt").read_bytes(), "".join(lines).encode())
                    with self.assertRaises(FileExistsError):
                        package(binary, out, root)
            with self.assertRaises(FileNotFoundError):
                package(root / "missing", root / "failed", root)
            self.assertFalse((root / "failed").exists())


if __name__ == "__main__":
    unittest.main()
