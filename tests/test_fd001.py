import unittest
from io import StringIO

import numpy as np

from fd001 import FEATURES, evaluation_windows, read_cycles, training_windows


def cycles(*engines):
    # Reverse the input to exercise sorting by both engine ID and cycle.
    rows = [
        f"{engine}  {cycle}  " + " ".join([str(1000 * engine + cycle)] * len(FEATURES))
        for engine, count in enumerate(engines, start=1)
        for cycle in range(1, count + 1)
    ]
    return read_cycles(StringIO("\n".join(reversed(rows))))


class WindowTests(unittest.TestCase):
    def test_exact_length_and_last_cycle_are_included(self):
        x, y = training_windows(cycles(49, 50, 51))
        self.assertEqual(x.shape, (3, 50, 24))
        np.testing.assert_array_equal(x[:, 0, 0], [2001, 3001, 3002])
        np.testing.assert_array_equal(x[:, -1, 0], [2050, 3050, 3051])
        np.testing.assert_array_equal(y, [0, 1, 0])

    def test_clipping_and_missing_training_windows(self):
        _, y = training_windows(cycles(180))
        self.assertEqual(y.max(), 125)
        with self.assertRaisesRegex(ValueError, "at least 50"):
            training_windows(cycles(5, 40))

    def test_evaluation_pads_on_left_and_uses_last_cycles(self):
        x = evaluation_windows(cycles(2, 4), [10, 20], length=3)
        np.testing.assert_array_equal(x[:, :, 0], [[0, 1001, 1002], [2002, 2003, 2004]])

    def test_mismatched_labels_cannot_broadcast(self):
        with self.assertRaisesRegex(ValueError, "one RUL label"):
            evaluation_windows(cycles(5, 6), [10])

    def test_duplicate_cycles_are_rejected(self):
        row = '1 1 ' + '0 ' * len(FEATURES) + '\n'
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_cycles(StringIO(row * 2))
