import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from visa_workspace.registry import Registry
from visa_workspace.results import metrics_valid
from visa_workspace.settings import Blocked
from visa_workspace.spec import METHODS, ROOT, SPECS, SPEC_SHA, read, sha

class ContractTests(unittest.TestCase):
    def test_matrix_matches_committed_specs(self):
        self.assertEqual(len(SPECS),16)
        self.assertEqual(sum(v["frozen"] for v in SPECS.values()),4)
        self.assertEqual(sum(len(v["protocols"])*len(METHODS) for v in SPECS.values()),168)
        self.assertEqual(sha(ROOT/"docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md"),SPEC_SHA)
        self.assertEqual({f.stem for f in (ROOT/"registry/experiments").glob("*.json")},set(SPECS))
        for key,spec in SPECS.items():
            self.assertEqual(read(ROOT/"registry/experiments"/f"{key}.json"),spec)
            self.assertEqual(read(ROOT/"experiments"/spec["dataset"]/spec["model_id"]/"experiment.yaml"),spec)
            self.assertNotEqual(spec["model_id"],"M08")
            self.assertTrue(spec["amp"] and spec["activation_checkpointing"])
            self.assertEqual((spec["expert_top_k"],spec["graph_top_k"],spec["warmup"],spec["epochs"]),(2,64,2000,120))
            self.assertEqual(spec["checkpoint_period"], 2)
            self.assertEqual((spec["batch"],spec["instances"]),(256,4) if key.startswith("C") else (128,8))

    def test_metrics_reject_missing_duplicate_or_mutated_identity(self):
        spec=SPECS["C-F-FULL"]
        lock=dict(step=24000,run_id="one",weight_sha="a"*64,evaluator_sha="b"*64,
                  identity={"resolved_config_sha":"c"*64})
        rows=[dict(experiment_id=spec["id"],run_id="one",dataset="CARGO",split="official_test",protocol=proto,
                   epoch=120,global_step=24000,postproc="plain",checkpoint_sha=lock["weight_sha"],
                   split_sha="d"*64,evaluator_sha=lock["evaluator_sha"],
                   resolved_config_sha=lock["identity"]["resolved_config_sha"], n_valid_query=3,n_query=4,
                   n_gallery=10,rank1_pct=50.0,map_pct=45.) for proto in spec["protocols"]]
        self.assertTrue(metrics_valid(rows,spec,lock,"plain"))
        self.assertFalse(metrics_valid(rows[:-1],spec,lock,"plain"))
        self.assertFalse(metrics_valid(rows[:-1]+rows[:1],spec,lock,"plain"))
        tampered=copy.deepcopy(rows)
        tampered[0]["map_pct"]=float("nan")
        self.assertFalse(metrics_valid(tampered,spec,lock,"plain"))

    def test_repair_never_trains_without_e120(self):
        from visa_workspace.workspace import run_pipeline
        with TemporaryDirectory() as target:
            session=SimpleNamespace(directory=Path(target),row={})
            with patch("visa_workspace.workspace.run_stage") as stage:
                self.assertRaises(Blocked,run_pipeline,session,repair=True)
                stage.assert_not_called()

    def test_e120_pipeline_skips_train_and_runs_all_methods_stage(self):
        from visa_workspace.workspace import run_pipeline
        with TemporaryDirectory() as target:
            directory=Path(target)
            (directory/"E120.pth").touch()
            session=SimpleNamespace(directory=directory,row={})
            with patch("visa_workspace.workspace.run_stage") as stage:
                run_pipeline(session,repair=True)
                names=[call.args[-1] for call in stage.call_args_list]
                self.assertNotIn("train",names)
                self.assertEqual(names[:2],["final-eval","efficiency"])

    def test_actual_git_cas_race_one_winner(self):
        with TemporaryDirectory() as root:
            remote=Path(root)/"test.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            store=Registry(str(remote),branch="refs/heads/cas-integration-test")
            store.initialize()
            def compete(owner):
                try:
                    return store.claim("C-F-E6",owner)
                except Blocked:
                    return None
            with ThreadPoolExecutor(max_workers=2) as executor:
                results=list(executor.map(compete,("first","second")))
            winners=[item for item in results if item is not None]
            self.assertEqual(len(winners),1)
            winner=winners[0]
            self.assertEqual(store.lease("C-F-E6",winner["owner"],winner["lease_id"]),winner)
            self.assertRaises(Blocked,store.owned_update,"C-F-E6","third",winner["lease_id"],status="COMPLETED")
            self.assertRaises(Blocked,store.owned_update,"C-F-E6",winner["owner"],winner["lease_id"],status="COMPLETED")
            released=store.owned_update("C-F-E6",winner["owner"],winner["lease_id"],status="TODO",owner=None,
                                        lease_id=None,phase="retry_pending")
            self.assertEqual(released["run_id"],winner["run_id"])
            self.assertEqual(released["status"],"TODO")

    def test_stale_is_metadata_not_a_fourth_state(self):
        from visa_workspace.registry import stale
        row=dict(status="RUNNING",heartbeat_at="2026-11-28T00:00:00+00:00")
        self.assertFalse(stale(row,"2026-11-28T23:59:59+00:00"))
        self.assertTrue(stale(row,"2026-11-29T00:00:00+00:00"))
        self.assertEqual(row["status"],"RUNNING")

    def test_report_provenance_and_zip_use_portable_metadata(self):
        from zipfile import ZipFile
        from visa_workspace.render import render
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "docs").mkdir()
            (root / "docs/DASHBOARD_INTRO.md").write_text("<!-- dashboard -->", encoding="utf-8")
            (root / "results").mkdir()
            table = root / "results/MASTER_RESULTS.csv"
            table.write_bytes(b"model,rank1_pct\n")
            with patch("visa_workspace.render.ROOT", root):
                render([], [], [], [], [])
            sources = read(root / "report/provenance_index.json")["sources"]
            self.assertEqual(sources, [{"file": "results/MASTER_RESULTS.csv", "sha256": sha(table)}])
            with ZipFile(root / ".local/REPORT_PACKAGE.zip") as archive:
                entry = archive.getinfo("tables/MASTER_RESULTS.csv")
                self.assertEqual((entry.create_system, entry.external_attr >> 16), (3, 0o100644))
                self.assertEqual(archive.read(entry), table.read_bytes())

class ModelTests(unittest.TestCase):
    def test_effective_configs_and_allowed_differences(self):
        from visa_workspace.model import resolved
        for spec in SPECS.values():
            cfg=resolved(spec)
            self.assertEqual(cfg.MODEL.BACKBONE.EXPERTS,spec["experts"])
            self.assertEqual(cfg.MODEL.BACKBONE.TOP_K,2)
            self.assertEqual(cfg.SOLVER.IMS_PER_BATCH,spec["batch"])
            self.assertEqual(cfg.DATALOADER.NUM_INSTANCE,spec["instances"])
            self.assertEqual(cfg.SOLVER.MAX_EPOCH,120)
            self.assertEqual(len(cfg.DATASETS.TESTS),0)
            self.assertFalse(cfg.DATASETS.COMBINEALL)
            self.assertEqual(cfg.INPUT.CAMERA,0)
            baseline=resolved(SPECS["C-F-PV4" if spec["dataset"]=="CARGO" else "L-F-PV4"]).dump().splitlines()
            candidate=cfg.dump().splitlines()
            import difflib
            changed={line[2:].split(":",1)[0].strip() for line in difflib.ndiff(baseline,candidate)
                     if line[:2] in ("+ ","- ")}
            self.assertLessEqual(changed,{"EXPERTS","PRETRAINED_LR_FACTOR","WORKSPACE_PV"})

    def test_e6_native_zero_and_protected_on_both_grids(self):
        import torch
        from visa_workspace.srcps import select_patches, original_top64
        generator=torch.Generator().manual_seed(0)
        for h,w in ((21,10),(21,12),(8,8)):
            x=torch.rand(2,h*w,generator=generator)
            y=torch.rand(2,h*w,generator=generator)
            features=torch.randn(2,h*w,16,generator=generator,requires_grad=True)
            for raw,a in zip((x,y),select_patches(x,y,features,h,w,0,0)[:2],strict=True):
                self.assertTrue(torch.equal(original_top64(raw),a))
            a,b,_=select_patches(x,y,features,h,w)
            for raw,idx in ((x,a),(y,b)):
                self.assertFalse(idx.requires_grad)
                self.assertTrue(torch.equal(idx[:,:48],raw.topk(48).indices))
                self.assertTrue(all(len(set(row))==64 for row in idx.tolist()))
            features.gather(1,a.unsqueeze(-1).expand(-1,-1,16)).sum().backward()
            self.assertEqual(int(features.grad.ne(0).sum()),2*64*16)

    def test_e7_top2_probability_grad_and_empty_group(self):
        import torch
        from visa_workspace.model import switch_balance
        logits=torch.tensor([[.27,.26,.24,.23]]).log().repeat(3,1).requires_grad_()
        index=torch.tensor([[0,1]]).expand(3,-1)
        value,(counts,mass,n,_,_)=switch_balance(logits,index)
        self.assertAlmostEqual(float(value.detach()),1.06,places=5)
        self.assertEqual(counts.tolist(),[3,3,0,0])
        self.assertEqual(n,3)
        self.assertFalse(counts.requires_grad)
        value.backward()
        self.assertTrue(logits.grad.isfinite().all())
        self.assertGreater(float(logits.grad.abs().sum()),0.)
        self.assertIsNone(switch_balance(logits[:0],index[:0])[1])

    def test_train_hooks_remove_final_eval(self):
        from visa_workspace.train import DefaultTrainer, Trainer, hooks
        sentinel=object()
        with patch.object(DefaultTrainer,"build_hooks",return_value=[hooks.EvalHook(999999,lambda: {}),
            hooks.PeriodicWriter([],20),sentinel]):
            self.assertEqual(Trainer.build_hooks(object.__new__(Trainer)),[sentinel])

    def test_train_row_path_firewall(self):
        from visa_workspace.datasets import freeze_rows
        with TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            (root/"test.jpg").touch()
            self.assertRaises(Blocked,freeze_rows,[(str(root/"test.jpg"),1,2,"Aerial")],root,root/"train")

    def test_resume_round_trip(self):
        import torch
        from fastreid.utils.env import RandomState
        from visa_workspace.train import Trainer
        model=torch.nn.Linear(3,2)
        optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,1)
        scaler=torch.amp.GradScaler("cpu",growth_interval=1)
        model(torch.tensor([[1.,2.,3.]])).sum().backward()
        optimizer.step()
        scheduler.step()
        objects=dict(optimizer=optimizer,scheduler=scheduler,grad_scaler=scaler,random_state=RandomState())
        original=model.weight.detach().clone()
        rng=torch.get_rng_state().clone()
        state=dict(model={k:v.clone() for k,v in model.state_dict().items()},identity={"tag":"fixture"},epoch=6,step=1200,
                   sampler_seed=0,**{key:obj.state_dict() for key,obj in objects.items()})
        with TemporaryDirectory() as directory:
            path=Path(directory)/"E006.pth"
            torch.save(state,path)
            with torch.no_grad():
                model.weight.zero_()
            torch.rand(3)
            t=SimpleNamespace(model=model,identity=state["identity"],spec=SPECS["C-F-E6"],iters_per_epoch=200,
                              checkpointer=SimpleNamespace(checkpointables=objects),sampler=SimpleNamespace(),
                              _trainer=SimpleNamespace(),data_loader=[],check_frozen=lambda:None)
            Trainer.restore(t,path)
            self.assertEqual(t.start_epoch,6)
            self.assertEqual(t.sampler.consumed,1200*256)
            self.assertTrue(torch.equal(model.weight,original) and torch.equal(torch.get_rng_state(),rng))
            t.identity={"tag":"different"}
            self.assertRaises(Blocked,Trainer.restore,t,path)

    def test_checkpoint_rotation_keeps_previous_until_new_commit(self):
        import torch
        from fastreid.utils.checkpoint import Checkpointer
        from visa_workspace.train import save_checkpoint
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            identity = {"id": "fixture"}
            saver = Checkpointer(torch.nn.Linear(2, 1), directory)
            save_checkpoint(saver, folder, 2, 400, identity, 0, {})
            old = folder / "E002.pth"
            with patch("visa_workspace.train.put", side_effect=OSError("write failed")):
                with self.assertRaises(OSError):
                    save_checkpoint(saver, folder, 4, 800, identity, 0, {})
            self.assertTrue(old.exists())
            self.assertFalse((folder / "E004.pth").exists())
            self.assertEqual(saver.save_dir, directory)
            save_checkpoint(saver, folder, 4, 800, identity, 0, {})
            save_checkpoint(saver, folder, 120, 24000, identity, 0, {})
            self.assertEqual([p.name for p in folder.glob("*.pth")], ["E120.pth"])
            self.assertEqual([p.name for p in folder.glob("*.manifest.json")], ["E120.manifest.json"])
            final = folder / "E120.pth"
            self.assertEqual(read(final.with_suffix(".manifest.json"))["sha256"], sha(final))
            self.assertEqual(torch.load(final, weights_only=True)["epoch"], 120)

    def test_qe_chunk_matches_upstream_formula(self):
        import numpy as np
        from visa_workspace.evaluation import alpha_qe,l2
        pixels=l2(np.random.default_rng(0).normal(size=(40,12)))
        out=alpha_qe(pixels,4,chunk=8)
        direct=alpha_qe(pixels,4,chunk=40)
        np.testing.assert_allclose(out,direct,rtol=1e-12,atol=1e-12)

if __name__=="__main__":
    unittest.main()
