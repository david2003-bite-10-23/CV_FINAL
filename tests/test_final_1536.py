import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn.functional import normalize

from visa_workspace.final_1536.gates import require_ready
from visa_workspace.final_1536.model import Proposed1536, post_bn_concat
from visa_workspace.final_v3.runtime import v3_resolved
from visa_workspace.registry import Registry, initial
from visa_workspace.settings import Blocked
from visa_workspace.spec import CONCAT_SPECS, ROOT, V3_SPECS, digest, read
from visa_workspace.train import Trainer


class Final1536(unittest.TestCase):
    def test_matrix_preserves_historical_ids_and_pv8_settings(self):
        self.assertEqual(set(CONCAT_SPECS),{"C-F-1536-FULL","L-F-1536-FULL"})
        self.assertFalse(set(CONCAT_SPECS)&set(V3_SPECS))
        for key,spec in CONCAT_SPECS.items():
            with self.subTest(key=key):
                self.assertEqual(spec,read(ROOT/f"registry/experiments/{key}.json"))
                cfg=v3_resolved(spec,device="cpu")
                b=cfg.MODEL.BACKBONE
                self.assertEqual((b.EXPERTS,b.TOP_K,b.GRAPH_TOP_K,b.PROMPT_LEN),(8,2,64,16 if key[0]=="C" else 8))
                self.assertEqual(tuple(b.STRIDE_SIZE),(12,12 if key[0]=="C" else 10))
                self.assertEqual(cfg.SOLVER.IMS_PER_BATCH,256 if key[0]=="C" else 128)
                self.assertEqual(cfg.SOLVER.WARMUP_ITERS,2000)
                self.assertEqual(cfg.SOLVER.CHECKPOINT_PERIOD,2)
                self.assertTrue(b.ACTIVATION_CHECKPOINTING and cfg.SOLVER.AMP.ENABLED)
                self.assertFalse(cfg.MODEL.LOSSES.TRI.NORM_FEAT)
                self.assertFalse(cfg.DATASETS.TESTS or cfg.DATASETS.COMBINEALL)
                self.assertEqual((spec["methods"],spec["feature_dim"]),(["plain"],1536))
        self.assertTrue(V3_SPECS["L-Z-VISA-E240"]["triplet_norm_feat"])

    def test_original_concat_rejects_pre_bn_wrong_head_order_and_equal(self):
        class Head(nn.Module):
            def __init__(self,value):
                super().__init__()
                self.bn=nn.BatchNorm1d(768)
                with torch.no_grad():
                    self.bn.running_mean.fill_(value)
                    self.bn.running_var.fill_(value+1)

            def forward(self,x):
                return self.bn(x.flatten(1))

        a,b=Head(1.).eval(),Head(3.).eval()
        f=torch.linspace(-4.,7.,1536).reshape(2,768)
        l=f.flip(1)*.25
        with torch.inference_mode():
            z=post_bn_concat(a,b,f,l)
            wanted=normalize(torch.cat((a.bn(f),b.bn(l)),1),dim=1)
            torch.testing.assert_close(z,wanted,atol=0,rtol=0)
            self.assertEqual(z.shape,(2,1536))
            self.assertEqual(z.dtype,torch.float32)
            for wrong in (normalize(torch.cat((f,l),1),dim=1),normalize(torch.cat((b.bn(l),a.bn(f)),1),dim=1),
                          normalize(torch.cat((normalize(a.bn(f)),normalize(b.bn(l))),1)),
                          post_bn_concat(a,b,f+1,l)):
                self.assertFalse(torch.allclose(z,wrong))
        with self.assertRaises(Blocked):
            post_bn_concat(a.train(),b,f,l)
        with self.assertRaises(Blocked):
            post_bn_concat(a.eval(),b,f[:,:32],l[:,:32])

    def test_full_global_uses_trained_f_head(self):
        class Head(nn.Module):
            def forward(self,x):
                return x.flatten(1)*2
        h=torch.randn(2,768)
        f=torch.randn(2,768)
        local=torch.randn(2,768)
        stub=SimpleNamespace(training=False,f_head=Head().eval(),local_head=Head().eval(),
                             encode_local=lambda batch:(h,f,local,None,None,None))
        torch.testing.assert_close(Proposed1536.forward(stub,{}),normalize(torch.cat((2*f,2*local),1)))

    def test_mismatched_checkpoint_rejected_before_load_into_model(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint.pth"
            torch.save(dict(identity={"id":"L-F-1536-FULL"},epoch=2,step=400),path)
            trainer=SimpleNamespace(identity={"id":"C-F-1536-FULL"},spec=CONCAT_SPECS["C-F-1536-FULL"],
                                    iters_per_epoch=200)
            with self.assertRaises(Blocked):
                Trainer.restore(trainer,path)

    def test_new_lease_race_blocked_and_owner_only(self):
        key="L-F-1536-FULL"
        with TemporaryDirectory() as tmp:
            remote=Path(tmp)/"test.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            registry=Registry(str(remote),branch="refs/heads/concat1536-test")
            registry.initialize()
            registry.update(key,lambda old:old or initial(CONCAT_SPECS[key]),lambda a,b:a==b,create=True)
            with patch("visa_workspace.final_1536.gates.read",return_value={"models":{key:{
                "status":"BLOCKED","can_claim":False,"reason":"test","spec_sha":digest(CONCAT_SPECS[key])}}}):
                with self.assertRaises(Blocked):
                    require_ready(CONCAT_SPECS[key])
            def compete(owner):
                try:
                    return registry.claim(key,owner)
                except Blocked:
                    return None
            # Substitute the already-audited gate here to isolate the actual Git CAS.
            with patch("visa_workspace.final_1536.gates.require_ready"),ThreadPoolExecutor(max_workers=2) as pool:
                winners=[x for x in pool.map(compete,("first","second")) if x]
            self.assertEqual(len(winners),1)
            winner=winners[0]
            self.assertEqual(registry.lease(key,winner["owner"],winner["lease_id"]),winner)
            with self.assertRaises(Blocked):
                registry.owned_update(key,"third",winner["lease_id"],phase="training",current_epoch=2)


if __name__=="__main__":
    unittest.main()
