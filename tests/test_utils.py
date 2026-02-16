import unittest

from src.agent.utils import safe_indices


class TestUtils(unittest.TestCase):
    def test_safe_indices_respects_budget(self):
        raw = [1, 2, 2, 3, 4]
        out = safe_indices(raw, max_slice=10, max_pick=3, history=[])
        self.assertEqual(len(out), 3)
        self.assertEqual(len(set(out)), 3)

    def test_safe_indices_bounds(self):
        raw = [-5, 100]
        out = safe_indices(raw, max_slice=9, max_pick=2, history=[])
        self.assertTrue(all(0 <= x <= 9 for x in out))


if __name__ == "__main__":
    unittest.main()
