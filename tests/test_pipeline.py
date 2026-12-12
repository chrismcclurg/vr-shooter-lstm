"""Pipeline tests: python -m pytest tests"""
import copy
import unittest

import numpy as np
import pandas as pd

from baselines import no_movement
from data import episodes, split
from evaluate import errors, times
from inputs import ro_inputs, sectors, wall_grids
from settings import ROOT


class Pipeline(unittest.TestCase):
    def test_no_lookahead_in_inputs(self):
        ep = episodes("participants")[0]
        cut = 100
        short = {k: (v[:cut + 30] if k not in ("name", "location") else v) for k, v in ep.items()}
        changed = copy.deepcopy(short)
        changed["pos"][cut + 1:] += 25.0
        for build in (ro_inputs, lambda e: [sectors(e, 10), wall_grids(e, 10)]):
            for a, b in zip(build(short), build(changed)):
                np.testing.assert_array_equal(a[:cut + 1], b[:cut + 1])

    def test_each_subject_tested_once(self):
        self.assertEqual(sorted(sum((split(f)[2] for f in range(5)), [])), list(range(60)))
        for fold in range(5):
            train, val, test = split(fold)
            self.assertEqual(len(set(train) | set(val) | set(test)), 60)

    def test_no_movement_matches_published(self):
        published = pd.read_csv(ROOT / "config" / "published.csv")
        for dataset in ("participants", "parkland"):
            result = []
            for ep in episodes(dataset):
                ts = times(len(ep["pos"]), 10)
                result.append(errors(no_movement(ep, ts, 10), ep, ts, dataset))
            row = published.query("set == @dataset and model == 'nm' and horizon_s == 5").iloc[0]
            np.testing.assert_allclose(np.mean(result, 0), [row.ape, row.fpe], atol=0.02)


if __name__ == "__main__":
    unittest.main()
