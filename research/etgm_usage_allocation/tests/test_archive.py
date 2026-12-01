"""Numerical and archive regression checks, no GPU or private data required."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from archive import curves, minimum, read_csv, verify_native


class ArchiveTest(unittest.TestCase):
    def test_exact_boundary(self):
        rows=[dict(m=5,kept_slots=8997,kept_pairs=8120,n_images=5000,weight_coverage=.98),
              dict(m=6,kept_slots=9000,kept_pairs=4250,n_images=5000,weight_coverage=.99)]
        self.assertEqual(minimum(rows)["m"],6)
        self.assertEqual(minimum(rows,pair=85)["m"],6)

    def test_pairs_are_not_slots(self):
        ids=np.array([[0,1]]*8+[[0,2]]*2)
        weights=np.tile([.8,.2],(10,1))
        c=curves(ids,weights,np.arange(8))
        self.assertEqual(c[1]["kept_slots"],18)
        self.assertEqual(c[1]["kept_pairs"],8)
        self.assertEqual(minimum(c)["m"],2)
        self.assertEqual(minimum(c,pair=85)["m"],3)

    def test_native_valid_and_incorrect(self):
        data=dict(row=np.array([3]),ids=np.array([[0,1]]),
                  weights=np.array([[.5,.5]]),logits=np.array([[4.,4.,0.,0.,0.,0.,0.,0.]]))
        self.assertEqual(verify_native(data,np.array([3])),(0.,1))
        with self.assertRaises(AssertionError):
            verify_native(dict(data,ids=np.array([[0,2]])),np.array([3]))

    def test_published_decisions_and_complete_coverage(self):
        rows=read_csv(ROOT/"data/capacity_decisions.csv")
        for cid,rule,expected in (("C-R0","R2",[6,2,2]),("L-R0","R1",[7,4,6]),("L-R0","R2",[7,4,7])):
            values=[int(r["fit_m"]) for r in rows if r["checkpoint_id"]==cid and r["rule_id"]==rule]
            self.assertEqual(values,expected)
        c02=next(r for r in rows if r["checkpoint_id"]=="C02" and r["rule_id"]=="R2" and r["group"]=="shared")
        self.assertEqual((c02["fit_m"],c02["fit_rank_held_min_m"]),("7","6"))
        coverage=read_csv(ROOT/"data/coverage_curves.csv")
        for c in coverage:
            if c["m"]=="8":
                self.assertEqual(int(c["kept_pairs"]),int(c["n_images"]))
                self.assertEqual(int(c["kept_slots"]),2*int(c["n_images"]))


if __name__=="__main__":
    unittest.main()
