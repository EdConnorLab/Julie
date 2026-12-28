"""Detected windows must cover every bin that passed the threshold, including the first.

Run from src/:  python -m unittest analyses.tests.test_threshold_window_times
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SRC = Path(__file__).resolve().parents[2]
for path in (SRC, SRC / 'analyses'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analyses.response_window_finder import threshold_window_detection as twd  # noqa: E402


def detect(counts, **kwargs):
    binned = pd.DataFrame({'NeuronID': ['n1'], 'TotalSpikeCountList': [counts]})
    with mock.patch.object(twd, 'compute_timebinned_spikecount_per_neuron', return_value=binned):
        df = twd.detect_response_windows_for_session('2023-01-01', 1, source=None, **kwargs)
    return list(zip(df['WindowStart_ms'], df['WindowEnd_ms']))


class TestWindowTimes(unittest.TestCase):
    def test_start_is_the_beginning_of_the_first_bin(self):
        self.assertEqual(detect([0] * 4 + [10] * 4 + [0] * 32), [(200, 400)])

    def test_window_can_start_at_picture_onset(self):
        self.assertEqual(detect([10] * 3 + [0] * 37), [(0, 150)])

    def test_other_bin_sizes(self):
        self.assertEqual(detect([0] * 4 + [10] * 4 + [0] * 32, bin_size=0.025), [(100, 200)])

    def test_every_position_in_the_trial(self):
        for first in range(37):
            with self.subTest(first=first):
                counts = [0] * first + [10] * 3 + [0] * (37 - first)
                self.assertEqual(detect(counts), [(first * 50, first * 50 + 150)])

    def test_two_bin_runs_are_still_dropped(self):
        self.assertEqual(detect([0] * 4 + [10] * 2 + [0] * 34), [])


if __name__ == '__main__':
    unittest.main()
