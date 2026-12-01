"""Synthetic checks for rank semantics and export. No real assets are read."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

import run_weights
from stats_rank import BINS, analyze, normalize
from weight_report import publish


def run(ids, raw, pids):
    n = len(ids)
    scores = np.tile([2.,1.], (n,1))
    return analyze(np.asarray(ids), scores, np.asarray(raw), np.asarray(pids), 8)[0]


class RankWeightsTest(TestCase):
    def test_equal_and_swapping_domination(self):
        ids = [[1,3],[3,1]]
        equal = run(ids, [[.5,.5]]*2, [1,2])
        high = run(ids, [[.9,.1]]*2, [1,2])
        for r in (equal,high):
            self.assertEqual(r["experts"][1]["global_weight_share"],.5)
            self.assertEqual(r["experts"][3]["global_weight_share"],.5)
        self.assertEqual(equal["stats"]["top1"]["mean"], .5)
        self.assertEqual(equal["stats"]["effective_mix"]["mean"], 2.)
        self.assertEqual(high["stats"]["top1"]["mean"], .9)
        self.assertLess(high["stats"]["effective_mix"]["mean"], 2.)

    def test_fixed_first(self):
        r = run([[2,1],[2,3]], [[.92,.08]]*2, [1,2])
        self.assertEqual(r["top1_first_99"],[2])
        self.assertEqual(r["experts"][2]["global_weight_share"],r["stats"]["top1"]["mean"])

    def test_raw_and_normalized(self):
        r = run([[1,3]], [[.6,.2]], [1])
        self.assertEqual(r["stats"]["coefficient_sum"]["mean"],.8)
        self.assertAlmostEqual(r["stats"]["top1"]["mean"],.75)
        self.assertAlmostEqual(r["stats"]["top2"]["mean"],.25)

    def test_mask_tie_unsorted_inversion_zero_nan(self):
        d = normalize([[2,1],[3,4],[1,5],[0,3],[0,2]], [[1.,2.],[1.,1.],[2.,1.],[2.,1.],[2.,1.]],
                      [[.3,.7],[.5,.5],[1.,0.],[np.nan,1.],[.5,.5]],
                      [[.8,.2],[.5,.5],[1.,0.],[.5,.5],[.5,.5]], [True,True,True,True,False])
        np.testing.assert_array_equal(d["ids"],[[1,2],[3,4],[1,5]])
        np.testing.assert_allclose(d["aggregate"],[[.2,.8],[.5,.5],[1.,0.]])
        self.assertEqual(d["invalid"]["nonfinite"],1)
        np.testing.assert_array_equal(d["excluded"],[3])
        r,_ = analyze(d["ids"],d["scores"],d["aggregate"],[1,2,3],8)
        self.assertEqual(r["equal"],1)
        self.assertEqual(r["zero_second"],1)
        self.assertEqual(r["inversion"],1/3)
        self.assertEqual(r["dominant_matches_first"],.5)

    def test_pid_weighting_and_seed(self):
        ids = [[1,3]]*4
        raw = [[.9,.1]]*3+[[.5,.5]]
        a = run(ids,raw,[1,1,1,2])
        b = run(ids,raw,[1,1,1,2])
        self.assertAlmostEqual(a["ci"]["top1"]["image_mean"],.8)
        self.assertAlmostEqual(a["ci"]["top1"]["pid_equal"],.7)
        self.assertEqual(a["ci"],b["ci"])

    def test_exact_bins(self):
        raw = [(v,1-v) for v in BINS]
        r = run([[1,3]]*len(raw),raw,list(range(len(raw))))
        self.assertEqual([b["count"] for b in r["bins"]],[1,1,1,1,1,1,2])

    def test_synthetic_report_bundle(self):
        with TemporaryDirectory() as temporary:
            out=Path(temporary)
            group=out/"shared"
            group.mkdir()
            r=run([[2,1],[2,3]],[[.92,.08]]*2,[1,2])
            r["pre_topk_selected_mass_mean"]=.7
            sections={f"{split}/{view}":r for split in ("fit","held","full") for view in ("all","Aerial","Ground")}
            run_weights.put(group/"summary.json",dict(n=2,invalid={},raw_sum_max_error=0,
                         replay=dict(replay_max_abs=0,replay_near_tie_rows=0),sections=sections))
            np.savez(group/"pmax.npz",held_all=[.92,.92])
            (out/"private.log").write_text("private",encoding="utf-8")
            manifest=dict(checkpoint="C02",status="PARTIAL",groups=dict(shared="DONE",aerial="PENDING",ground="PENDING"))
            report,bundle=publish(out,manifest,None,None,None)
            self.assertIn("92.000%",report.read_text(encoding="utf-8"))
            with ZipFile(bundle) as package:
                self.assertIn("rank_summary.csv",package.namelist())
                self.assertIn("figures/shared_distribution.png",package.namelist())
                self.assertFalse(any(n.endswith((".npz",".log")) for n in package.namelist()))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
