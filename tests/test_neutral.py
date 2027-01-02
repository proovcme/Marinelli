import unittest

import neutral


class NeutralTest(unittest.TestCase):
    def test_published_results(self):
        rows = neutral.load()
        self.assertEqual(len(rows), 27)
        result = neutral.aggregate(rows)
        self.assertEqual(len(result), 9)
        for key, expected in [(("A", "joint"), .452), (("B", "joint"), .496),
                              (("B", "id80"), .489)]:
            self.assertAlmostEqual(result[key][0], expected, places=3)

    def test_unpaired_or_invalid(self):
        rows = neutral.load()
        for bad in [rows[:-1], rows + rows[:1],
                    [dict(rows[0], similarity="nan")] + rows[1:],
                    [dict(rows[0], asr_agreement="1.1")] + rows[1:]]:
            with self.assertRaises(ValueError):
                neutral.aggregate(bad)
