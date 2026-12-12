"""No real images, model tensors or experiment outputs are used by these tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

import run_usage as run
from allocation import curve,hit_order,minimum_slots,profiles
from stats_rank import analyze
from usage_report import publish
from visa_workspace.spec import put


class LAGPeRUsageTest(TestCase):
    def setUp(self):
        self.ids=np.array([[0,1],[1,2],[2,3],[3,4],[4,5],[5,6],[6,7],[7,0]])
        self.w=np.repeat([[.9,.1]],8,axis=0)
        self.pids=np.repeat(np.arange(4),2)

    def test_archived_integer_jx_multiplier(self):
        source={"SOLVER":{"PRETRAINED_LR_FACTOR":1},
                "MODEL":{"BACKBONE":{"TOP_K":2,"EXPERTS":8}},
                "DATASETS":{"TESTS":["excluded"],"COMBINEALL":True}}
        cfg=run.evaluation_config(source,"cpu")
        self.assertEqual(cfg.SOLVER.PRETRAINED_LR_FACTOR,1.0)
        self.assertIs(type(cfg.SOLVER.PRETRAINED_LR_FACTOR),float)
        self.assertIs(type(source["SOLVER"]["PRETRAINED_LR_FACTOR"]),int)
        self.assertEqual((cfg.MODEL.BACKBONE.TOP_K,cfg.MODEL.BACKBONE.EXPERTS),(2,8))
        self.assertFalse(cfg.DATASETS.TESTS)
        self.assertFalse(cfg.DATASETS.COMBINEALL)

    def test_conservation_and_exact_threshold(self):
        a,_=analyze(self.ids,np.repeat([[2.,1.]],8,axis=0),self.w,self.pids,8)
        self.assertEqual(sum(e["first_count"]+e["second_count"] for e in a["experts"]),16)
        self.assertAlmostEqual(sum(e["slot_share"] for e in a["experts"]),1)
        self.assertAlmostEqual(sum(e["global_weight_share"] for e in a["experts"]),1)
        self.assertEqual(minimum_slots([4000,8997,10000],5000,2,90),3)
        self.assertEqual(minimum_slots([4000,9000,10000],5000,2,90),2)
        n=np.cumsum(sorted([1164,952,5084,1094,146,854,220,654],reverse=True))
        self.assertEqual(n[4],9148)
        self.assertEqual(minimum_slots(n,5084,2,90),6)

    def test_slot_vs_full_pair_and_minimum_k(self):
        ids=np.array([[0,1]]*8+[[0,2]]*2)
        w=np.repeat([[.95,.05]],10,axis=0)
        r=curve(ids,w,[0,1,2])
        self.assertEqual(r["rows"][1]["slot"],.9)
        self.assertEqual(r["rows"][1]["pair"],.8)
        self.assertEqual(r["threshold"]["90"]["slot"],2)
        self.assertEqual(r["threshold"]["90"]["pair"],3)
        self.assertEqual(curve(ids[:8],w[:8],[0,1])["threshold"]["90"]["slot"],2)
        both,_=analyze(ids[:8],np.tile([2,1],(8,1)),w[:8],np.arange(8),2)
        same,_=analyze(ids[:8],np.tile([2,1],(8,1)),np.repeat([[.5,.5]],8,axis=0),np.arange(8),2)
        self.assertEqual(both["effective_slot"],2)
        self.assertLess(both["stats"]["effective_mix"]["mean"],same["stats"]["effective_mix"]["mean"])

    def test_alt_90_10_differs_from_50_50(self):
        pair=np.array([[1,3],[3,1]])
        d=[analyze(pair,np.tile([2,1],(2,1)),np.tile(w,(2,1)),np.arange(2),8)[0]
           for w in ([.5,.5],[.9,.1])]
        self.assertEqual(d[0]["experts"][1]["global_weight_share"],d[1]["experts"][1]["global_weight_share"])
        self.assertNotEqual(d[0]["stats"]["top1"]["mean"],d[1]["stats"]["top1"]["mean"])

    def test_locked_sort_and_pid_repeatability(self):
        ids=np.array([[0,1],[0,1],[4,5],[4,5]])
        parts=np.array(["fit","fit","held","held"])
        pids=np.array([0,1,2,3])
        a=profiles(ids,np.tile([.8,.2],(4,1)),parts,pids)
        b=profiles(ids,np.tile([.8,.2],(4,1)),parts,pids)
        self.assertEqual(a,b)
        self.assertEqual(a["held"]["order"][:2],[4,5])
        self.assertEqual(a["fit_locked_held"]["order"][:2],[0,1])
        self.assertEqual(a["fixed_fit_held"]["slot"],0)
        self.assertTrue(a["sensitive"])
        order,ties=hit_order(self.ids)
        self.assertEqual(order.tolist(),list(range(8)))
        self.assertEqual(ties,[list(range(8))])

    def test_native_validation_and_shard_resume(self):
        logits=np.array([[3,3,1,0,0,0,0,0],[4,2,1,0,0,0,0,0]],dtype="f4")
        ids=np.array([[1,0],[0,1]])
        weights=np.array([[.5,.5],[.88079708,.11920292]],dtype="f4")
        self.assertLess(run.assert_native_capture(logits,ids,weights),2e-6)
        with self.assertRaises(ValueError):
            run.assert_native_capture(logits,ids[:,::-1],weights[:,::-1])
        with self.assertRaises(ValueError):
            run.assert_native_capture(logits,np.zeros_like(ids),weights)
        with self.assertRaises(ValueError):
            run.assert_native_capture(logits,ids,weights+np.nan)
        with self.assertRaises(ValueError):
            run.assert_native_capture(logits,ids,weights*.9)
        with self.assertRaises(ValueError):
            curve(np.array([[0,1,2]]),np.array([[.5,.4,.1]]),[0,1,2])
        rows=[["x","p0","c","Aerial","fit"],["y","p1","c","Ground","held"]]
        data={}
        for group in run.GROUPS:
            select=run.expected(group,rows,0,2)
            data[group]=dict(row=select,logits=logits[select],ids=ids[select],weights=weights[select])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            self.assertIsNone(run.cache_read(path,rows,0,2,"key"))
            run.store_shard(path,data,0,2,"key")
            records=run.cache_read(path,rows,0,2,"key")
            np.testing.assert_array_equal(records["ground"]["row"],[1])
            with self.assertRaises(ValueError):
                run.cache_read(path,rows,0,2,"wrong key")
            rows[0][3]="Ground"
            with self.assertRaises(ValueError):
                run.cache_read(path,rows,0,2,"key")

    def test_split_and_blocked_package(self):
        rows=[[f"bounding_box_train/p{i}.jpg",f"lagper_{i}",0,("Aerial" if i%2 else "Ground")] for i in range(10)]
        d=run.make_rows(dict(rows=rows),None,None)
        self.assertEqual(sum(r[4]=="held" for r in d),1)
        with self.assertRaises(ValueError):
            run.make_rows(dict(rows=rows+[rows[0]]),None,None)
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            put(out/"private_rows.json",rows)
            path,archive=publish(out,dict(status="BLOCKED"),None,{})
            self.assertNotIn("90% 派送規則候選",path.read_text(encoding="utf-8"))
            with ZipFile(archive) as z:
                self.assertEqual(z.namelist(),["report.md"])

    def test_original_camera_metadata_and_full_package(self):
        src=["bounding_box_train/0001/0001_c13_x.jpg","lagper_1","lagper_12","Aerial","held"]
        self.assertEqual(run.evaluation_item(src,Path("example"))[1:],(1,12,"Aerial"))
        with self.assertRaises(ValueError):
            run.evaluation_item([*src[:2],"lagper_13",*src[3:]],Path("example"))
        stats,_=analyze(self.ids,np.tile([2.,1.],(8,1)),self.w,self.pids,8)
        parts=np.array(["fit"]*4+["held"]*4)
        allocation=profiles(self.ids,self.w,parts,self.pids)
        summary={g:dict(sections=dict(fit=stats,held=stats,full=stats),allocation=allocation,
              shared_views={},coverage_audit=dict(fit={},held={},full={})) for g in run.GROUPS}
        with TemporaryDirectory() as temp, patch("usage_report.refs",return_value=[]):
            out=Path(temp)
            path,archive=publish(out,dict(status="DONE"),None,summary)
            self.assertIn("90% 派送規則候選",path.read_text(encoding="utf-8"))
            with ZipFile(archive) as z:
                self.assertIn("capacity_decision.csv",z.namelist())
                self.assertIn("figures/shared.png",z.namelist())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
