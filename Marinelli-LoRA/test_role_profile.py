import unittest, json, tempfile, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from role_profile import create, validate


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = json.loads(create(self.root, "one", "Performer", "Part").read_text())

    def test_isolation(self):
        other = json.loads(
            create(
                self.root, "two", "Performer", "Another part", ["ref", "ref"]
            ).read_text()
        )
        self.assertEqual(other["sources"], ["ref"])
        for key in ["bank", "cache", "identity", "anchor", "manifest"]:
            self.assertNotEqual(other[key], self.cfg[key])
        with self.assertRaises(FileExistsError):
            create(self.root, "one", "Other", "Part")
        with self.assertRaises(ValueError):
            create(self.root, "../out", "Other", "Part")

    def test_splits(self):
        cfg = self.cfg
        cfg["model"] = str(self.root)
        for k in ("anchor", "identity"):
            Path(cfg[k]).touch()
        rows = []
        for i, k in enumerate(["train", "val"]):
            name = f"{i}.wav"
            (Path(cfg["bank"]) / name).touch()
            rows.append(dict(file=name, text="OK", episode=i, split=k))

        def check():
            Path(cfg["manifest"]).write_text(json.dumps(rows))
            return validate(cfg)

        self.assertEqual(check(), 2)
        for key, value in [("episode", 0), ("file", "../anchor.wav"), ("role", "two")]:
            before = rows[-1].copy()
            rows[-1][key] = value
            with self.assertRaises(ValueError):
                check()
            rows[-1] = before


if __name__ == "__main__":
    unittest.main()
