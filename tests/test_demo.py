import tempfile
import unittest
from pathlib import Path
from demo import DATA, load, aggregate


class Experiment(unittest.TestCase):
    def test_published_results(self):
        rows = aggregate(load())
        self.assertEqual(
            [round(x["voice"], 4) for x in rows.values()], [0.6178, 0.603, 0.6245]
        )
        self.assertEqual(
            [round(x["curve"], 2) for x in rows.values()], [2.54, 2.59, 3.28]
        )
        self.assertEqual([x["matches"] for x in rows.values()], [6, 6, 7])

    def test_scene_effects(self):
        for scene in "ABC":
            rows = aggregate(load(), scene)
            self.assertGreater(rows[100]["curve"], rows[0]["curve"])
            self.assertEqual(rows[40]["n"], 3)

    def test_bad_pairings(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "data.csv"
            lines = DATA.read_text().splitlines()
            for bad in [
                lines[:-1],
                lines + [lines[1]],
                lines[:1] + [lines[1].replace("0.5548", "nan")] + lines[2:],
            ]:
                f.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    load(f)
