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
from visa_workspace.spec import EFFICIENCY_MODELS, JX747, LAGPER_PARTS, METHODS, PARTS, PV622, PV747, UNCLAIMABLE, ROOT, SPECS, SPEC_SHA, read, sha

class ContractTests(unittest.TestCase):
    def test_full_tasks_are_disabled_and_pv622_is_cargo_only(self):
        from visa_workspace.registry import initial
        from visa_workspace.workspace import claimable

        registry = Registry("fixture")
        self.assertEqual(UNCLAIMABLE, {"C-F-FULL", "C-Z-FULL", "L-F-FULL", "L-Z-FULL"})
        for key in UNCLAIMABLE:
            row = initial(SPECS[key])
            self.assertEqual(row["phase"], "paused")
            self.assertFalse(claimable(row, "member"))
            with self.assertRaisesRegex(Blocked, "disabled"):
                registry.claim(key, "member")
            with self.assertRaisesRegex(Blocked, "disabled"):
                registry.retry(key, "member")
            with self.assertRaisesRegex(Blocked, "disabled"):
                registry.accept_handoff(key, "member", row)
        self.assertTrue(claimable(initial(SPECS[PV622]), "member"))
        self.assertEqual(SPECS[PV622]["experts_per_group"], [6, 2, 2])
        self.assertEqual(SPECS[PV622]["expert_top_k"], 2)
        lagper = SPECS[JX747]
        self.assertFalse(claimable(initial(lagper), "member"))
        with self.assertRaisesRegex(Blocked, "disabled"):
            registry.claim(JX747, "member")
        self.assertEqual(lagper["experts_per_group"], [7, 4, 7])
        self.assertEqual(lagper["expert_top_k"], 2)
        self.assertEqual(lagper["initialization"], "JX")
        self.assertEqual(lagper["protocols"], SPECS["L-R0"]["protocols"])
        pv747 = SPECS[PV747]
        self.assertTrue(claimable(initial(pv747), "member"))
        self.assertEqual(pv747["experts_per_group"], [7, 4, 7])
        self.assertEqual(pv747["expert_top_k"], 2)
        self.assertEqual(pv747["initialization"], "E240")
        self.assertEqual(pv747["pretrained_lr_factor"], .2)


    def test_explicit_claim_reserves_unowned_task_before_inventory_and_keeps_reuse_identity(self):
        from visa_workspace import workspace

        key = "L-R0-OFFICIAL"
        todo = dict(status="TODO", phase="archive_pending", owner=None, run_id=None)
        reserved = dict(status="RUNNING", phase="archive_pending", owner="member", run_id=None, lease_id="lease")
        registry = SimpleNamespace(snapshot=lambda: ("fixture", {key: todo}))
        with (patch.object(workspace, "target", return_value=("fixture", "member")),
              patch.object(workspace, "Registry", return_value=registry),
              patch.object(workspace, "approval_for", return_value={"disposition": "archive_pending", "blocker": None}),
              patch.object(workspace, "check_claim_local") as local_check,
              patch.object(Registry, "claim", return_value=reserved) as claim):
            registry.claim = claim
            self.assertEqual(workspace.claim({}, key), reserved)
            claim.assert_called_once_with(key, "member", approved_run=None, defer_run=True)
            local_check.assert_not_called()

        registry = Registry("fixture")
        with patch.object(registry, "update", side_effect=lambda key, change, verify: change(todo)):
            row = registry.claim(key, "member", defer_run=True)
        self.assertIsNone(row["run_id"])
        self.assertEqual(row["phase"], "archive_pending")
        with patch.object(registry, "update", side_effect=lambda key, change, verify: change(row)):
            bound = registry.owned_update(key, "member", row["lease_id"], run_id="source-run", phase="preflight")
        self.assertEqual(bound["run_id"], "source-run")
        with patch.object(registry, "update", side_effect=lambda key, change, verify: change(bound)):
            with self.assertRaisesRegex(Blocked, "run_id is immutable"):
                registry.owned_update(key, "member", row["lease_id"], run_id="other-run")

    def test_shared_efficiency_gate_exclusive_claim_and_resume(self):
        from visa_workspace.registry import EFFICIENCY_TASK, efficiency_inputs, process
        from visa_workspace.spec import digest, put
        with TemporaryDirectory() as directory, TemporaryDirectory() as edit:
            remote=Path(directory)/"registry.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            reg=Registry(str(remote))
            reg.initialize()
            _, original=reg.snapshot(include_project=True)
            self.assertEqual(len(original),len(SPECS)+1)
            with self.assertRaises(Blocked):
                reg.claim_efficiency("first",{},"machine")
            process(edit,"init","-q")
            reg.fetch(edit)
            for key,spec in SPECS.items():
                row=original[key]
                ident=dict(id=key,spec_sha=digest(spec))
                row.update(status="RUNNING",current_epoch=120,run_id=key,final_allowlist=dict(
                    experiment_id=key,epoch=120,run_id=key,identity=ident,weight_sha="a"*64,test_split_sha="b"*64))
                put(reg.state(edit,key),row)
            reg.commit(edit,"Fixture locked E120s")
            process(edit,"push",str(remote),f"HEAD:{reg.branch}")
            _, before=reg.snapshot()
            locks=efficiency_inputs(before)
            self.assertEqual(set(locks), EFFICIENCY_MODELS)
            self.assertEqual(len(locks),18)
            def try_claim(owner):
                try:
                    return reg.claim_efficiency(owner,locks,"machine")
                except Blocked:
                    return None
            with ThreadPoolExecutor(max_workers=2) as executor:
                claims=[row for row in executor.map(try_claim,("first","second")) if row]
            self.assertEqual(len(claims),1)
            owner,lease=claims[0]["owner"],claims[0]["lease_id"]
            with self.assertRaises(Blocked):
                reg.efficiency_update("other",lease,[])
            reg.efficiency_update(owner,lease,["C-R0"])
            reg.release_efficiency(owner,lease)
            with self.assertRaises(Blocked):
                reg.claim_efficiency(owner,locks,"other-machine")
            resumed=reg.claim_efficiency(owner,locks,"machine")
            self.assertEqual(resumed["measured"],["C-R0"])
            final=reg.efficiency_update(owner,resumed["lease_id"],list(locks))
            self.assertEqual((final["id"],final["status"]),(EFFICIENCY_TASK,"COMPLETED"))
            self.assertEqual(reg.snapshot()[1],before)

    def test_incomplete_shared_task_and_individual_measurement_are_blocked(self):
        from scripts.benchmark import cli
        from visa_workspace.registry import EFFICIENCY_TASK, initial_efficiency
        from visa_workspace.workspace import run_stage
        args=SimpleNamespace(register=False,status=False,missing=False,claim=True)
        registry=SimpleNamespace(snapshot=lambda **_:("fixture",{EFFICIENCY_TASK:initial_efficiency()}))
        with (patch("scripts.benchmark.hardware_profile") as gpu,
              patch("scripts.benchmark.locked_weight") as weight):
            with self.assertRaisesRegex(Blocked,"waits for locked E120s"):
                cli(registry,"member",{},args)
            gpu.assert_not_called()
            weight.assert_not_called()
        session=SimpleNamespace(spec=SPECS["C-R0"],local={},directory=Path("."),confirm=lambda:None)
        with patch("visa_workspace.artifacts.benchmark") as original:
            self.assertRaisesRegex(Blocked,"Per-model GPU measurements are closed",run_stage,session,"efficiency")
            original.assert_not_called()

    def test_top3_registry_migration_is_additive_and_idempotent(self):
        from visa_workspace.spec import OFFICIAL_TOP3
        with TemporaryDirectory() as folder:
            remote=Path(folder)/"isolated.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            registry=Registry(str(remote))
            with patch("visa_workspace.registry.SPECS", {k:s for k,s in SPECS.items() if k != OFFICIAL_TOP3}):
                registry.initialize()
            owned=registry.claim("L-R0","fixture")
            head, before=registry.snapshot()
            self.assertFalse(before[OFFICIAL_TOP3]["registered"])
            with self.assertRaises(Blocked):
                registry.claim(OFFICIAL_TOP3,"fixture")
            added=registry.register_top3()
            new_head, after=registry.snapshot()
            self.assertNotEqual(new_head,head)
            self.assertEqual(added["status"],"TODO")
            self.assertIsNone(added["owner"])
            self.assertEqual(after["L-R0"],owned)
            self.assertEqual({k:s for k,s in after.items() if k != OFFICIAL_TOP3},
                             {k:s for k,s in before.items() if k != OFFICIAL_TOP3})
            self.assertEqual(registry.register_top3(),added)
            self.assertEqual(registry.snapshot()[0],new_head)

    def test_top3_pipeline_publishes_before_formal_evaluation(self):
        from tempfile import TemporaryDirectory
        from visa_workspace.workspace import run_pipeline
        with TemporaryDirectory() as folder:
            session=SimpleNamespace(key="L-R0-OFFICIAL",directory=Path(folder),row={})
            with patch("visa_workspace.workspace.run_stage") as stage:
                run_pipeline(session)
        self.assertEqual([c.args[1] for c in stage.call_args_list[:3]],["train","upload","final-eval"])

    def test_top3_evaluation_blocks_before_reading_test_without_public_weight(self):
        from visa_workspace.workspace import run_stage
        spec=SPECS["L-R0-OFFICIAL"]
        with TemporaryDirectory() as folder:
            root=Path(folder)
            session=SimpleNamespace(key=spec["id"],spec=spec,local={},directory=root,
                                    row={},confirm=lambda: {})
            with (patch("visa_workspace.workspace.official_weight",return_value=(root/"E120.pth",{}, {},False)),
                  patch("visa_workspace.settings.dataset_inputs",return_value=(root,318)),
                  patch("visa_workspace.datasets.test_manifest") as test):
                with self.assertRaisesRegex(Blocked,"requires verified anonymous E120"):
                    run_stage(session,"final-eval")
                test.assert_not_called()

    def test_top3_rejects_a_top2_checkpoint_before_loading_weights(self):
        from visa_workspace.evaluation import checkpoint_proof
        from visa_workspace.spec import digest, put
        with TemporaryDirectory() as folder:
            root=Path(folder)
            manifest={"steps_per_epoch":318}
            manifest["sha256"]=digest(manifest)
            identity=dict(id="L-R0",run_id="fixture",manifest_sha=manifest["sha256"],
                          spec_sha=digest(SPECS["L-R0"]))
            path=root/"E120.pth"
            path.touch()
            put(root/"identity.json",identity)
            put(root/"train_manifest.json",manifest)
            put(root/"E120.manifest.json",dict(epoch=120,step=38160,identity=identity,sha256=sha(path)))
            with patch("visa_workspace.evaluation.torch.load") as load:
                self.assertRaises(Blocked,checkpoint_proof,root,SPECS["L-R0-OFFICIAL"],"fixture")
                load.assert_not_called()

    def test_retired_run_stays_out_of_formal_results_and_cannot_be_synced(self):
        from visa_workspace.results import aggregate, stage_artifacts
        from visa_workspace.spec import put

        with TemporaryDirectory() as folder:
            root = Path(folder)
            spec = SPECS["C-Z-FULL"]
            run = "retired-fixture"
            put(root/"registry/retired_runs.json", {spec["id"]: {run: {"reason": "fixture"}}})
            published = root/"results/runs"/spec["id"]/run
            put(published/"artifact_manifest.json", {"lock": {"run_id": run}, "sha256": {"missing": "fixture"}})
            with patch("visa_workspace.results.ROOT", root), patch("visa_workspace.results.RESULTS", root/"results"):
                self.assertEqual(aggregate(), ([], [], [], []))
                with self.assertRaisesRegex(Blocked, "retired"):
                    stage_artifacts(root, spec, published, {"run_id": run})

    def test_readme_checklist_distinguishes_training_from_verification(self):
        from visa_workspace.render import training_checklist
        rows = training_checklist({
            "L-R0": dict(status="RUNNING", phase="training", owner="member", current_epoch=12),
            "C-R0": dict(status="RUNNING", phase="retrieval", owner="peer", current_epoch=120),
            "L-F-PV8": dict(status="RUNNING", phase="training", stale=True, owner="other", current_epoch=8),
            "C-F-PV8": dict(status="COMPLETED", owner="peer", current_epoch=120),
        })
        self.assertIn("M01 JX8（`L-R0`） | 2 | 否 | member | 訓練中 | 12/120 | ☐ | ☐", rows)
        self.assertIn("已完訓・待驗收 | 120/120 | ☑ | ☐", rows)
        self.assertIn("心跳逾時 | 8/120 | ☐ | ☐", rows)
        self.assertIn("已驗收 | 120/120 | ☑ | ☑", rows)
        self.assertIn("未認領・未開始 | 0/120 | ☐ | ☐", rows)

    def test_readme_preserves_generated_claim_and_efficiency_panels(self):
        from visa_workspace.final_v3.dashboard import README_HIDDEN_MODELS, validate_public
        from visa_workspace.spec import ARCHIVED_FROM_ACTIVE, FORMAL_SPECS, V3_EFFICIENCY_TASK

        template = (ROOT / "docs/DASHBOARD_INTRO.md").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        markers = ("<!-- training-checklist -->", "<!-- shared-efficiency -->", "## 模型架構")
        self.assertTrue(all(template.count(marker) == 1 for marker in markers))
        self.assertEqual(sorted(markers, key=template.index), list(markers))
        headings = ("## 正式訓練 Checklist", "## 原始 ViSA", "## 獨立 Efficiency Table")
        self.assertTrue(all(readme.count(heading) == 1 for heading in headings))
        self.assertEqual(sorted(headings, key=readme.index), list(headings))
        start, end = (readme.index(heading) for heading in headings[:2])
        board = readme[start:end]
        self.assertNotIn("<details", board.lower())
        self.assertIn("### CARGO", board)
        self.assertIn("### LAGPeR", board)
        header = "| 模型／任務 | 是否可以認領 | 負責人 | 狀態 | Epoch | 完訓 | 驗收 |"
        self.assertEqual(board.count(header), 2)
        for key, spec in (SPECS | FORMAL_SPECS).items():
            if key not in ARCHIVED_FROM_ACTIVE:
                hidden = spec["model_id"] in README_HIDDEN_MODELS
                self.assertEqual(board.count(f"`{key}`"), 0 if hidden else 1)
        self.assertIn(f"`{V3_EFFICIENCY_TASK}`", readme[readme.index(headings[2]):])
        validate_public(readme)

    def test_training_console_renders_events_without_logging_every_batch(self):
        import io
        import json
        from visa_workspace.console import PREFIX, TrainingConsole
        stream = io.StringIO()
        console = TrainingConsole(stream)
        event = dict(kind="progress", timestamp="2026-11-28 22:33:00 +0800", model="L-R0",
                     epoch=1, epochs=120, step=0, steps=318, loss=None, elapsed=0)
        self.assertTrue(console.handle("Old API warning\n"))
        self.assertFalse(console.handle(PREFIX + json.dumps(event)))
        self.assertFalse(console.handle(PREFIX + json.dumps(dict(event, step=1, loss=1, elapsed=2))))
        self.assertFalse(console.handle(PREFIX + json.dumps(dict(event, step=318, loss=1, elapsed=660))))
        self.assertTrue(console.handle("BLOCKED: checkpoint mismatch\n"))
        output = stream.getvalue()
        self.assertIn("E001/120", output)
        self.assertIn("318/318 | loss 1.0000 | ETA 0:00:00", output)
        self.assertNotIn("Old API warning", output)
        self.assertNotIn("\r", output)
        self.assertEqual(console.error, "BLOCKED: checkpoint mismatch")

    def test_matrix_matches_committed_specs(self):
        from visa_workspace.spec import FORMAL_SPECS
        self.assertEqual(len(SPECS),22)
        self.assertEqual(sum(s["dataset"] == "LAGPeR" for s in SPECS.values()),12)
        self.assertEqual({s["id"] for s in SPECS.values() if s["expert_top_k"] == 3},{"L-R0-OFFICIAL"})
        self.assertEqual(sum(v["frozen"] for v in SPECS.values()),4)
        self.assertEqual(sum(len(v["protocols"])*len(METHODS) for v in SPECS.values()),228)
        self.assertEqual(sha(ROOT/"docs/specs/VISA_TEAM_WORKSPACE_BOOTSTRAP_v1.5.md"),SPEC_SHA)
        self.assertEqual({f.stem for f in (ROOT/"registry/experiments").glob("*.json")},set(SPECS) | set(FORMAL_SPECS))
        for key,spec in SPECS.items():
            self.assertEqual(read(ROOT/"registry/experiments"/f"{key}.json"),spec)
            self.assertEqual(read(ROOT/"experiments"/spec["dataset"]/spec["model_id"]/"experiment.yaml"),spec)
            self.assertNotEqual(spec["model_id"],"M08")
            self.assertTrue(spec["amp"] and spec["activation_checkpointing"])
            self.assertEqual((spec["graph_top_k"],spec["warmup"],spec["epochs"]),(64,2000,120))
            self.assertEqual(spec["checkpoint_period"], 2)
            self.assertEqual((spec["batch"],spec["instances"]),(256,4) if key.startswith("C") else (128,8))

    def test_metrics_reject_missing_duplicate_or_mutated_identity(self):
        spec=SPECS["C-F-FULL"]
        lock=dict(step=24000,run_id="one",weight_sha="a"*64,evaluator_sha="b"*64,
                  test_split_sha="d"*64,
                  identity={"resolved_config_sha":"c"*64,"code_sha":"e"*40})
        rows=[dict(experiment_id=spec["id"],run_id="one",dataset="CARGO",split="official_test",protocol=proto,
                   epoch=120,global_step=24000,postproc="plain",checkpoint_sha=lock["weight_sha"],
                   split_sha="d"*64,evaluator_sha=lock["evaluator_sha"],
                   resolved_config_sha=lock["identity"]["resolved_config_sha"], n_valid_query=3,n_query=4,
                   n_gallery=10,rank1_pct=50.0,map_pct=45.,model_id=spec["model_id"],
                   group_ids=[spec["group"]],seed=spec["seed"],code_sha="e"*40,hardware_id="f"*64,
                   timestamp="2026-11-28T00:00:00+00:00",source_kind="official",
                   verification_level="raw") for proto in spec["protocols"]]
        self.assertTrue(metrics_valid(rows,spec,lock,"plain"))
        self.assertFalse(metrics_valid(rows[:-1],spec,lock,"plain"))
        self.assertFalse(metrics_valid(rows[:-1]+rows[:1],spec,lock,"plain"))
        tampered=copy.deepcopy(rows)
        tampered[0]["map_pct"]=float("nan")
        self.assertFalse(metrics_valid(tampered,spec,lock,"plain"))

    def test_repair_never_trains_without_e120(self):
        from visa_workspace.workspace import run_pipeline
        with TemporaryDirectory() as target:
            from unittest.mock import Mock
            session=SimpleNamespace(directory=Path(target),row={},key="C-F-FULL",update=Mock())
            with patch("visa_workspace.workspace.run_stage") as stage:
                self.assertRaises(Blocked,run_pipeline,session,repair=True)
                stage.assert_not_called()

    def test_e120_pipeline_skips_train_and_runs_all_methods_stage(self):
        from visa_workspace.workspace import run_pipeline
        with TemporaryDirectory() as target:
            directory=Path(target)
            (directory/"E120.pth").touch()
            session=SimpleNamespace(directory=directory,row={},key="C-F-FULL")
            with patch("visa_workspace.workspace.run_stage") as stage:
                run_pipeline(session,repair=True)
                names=[call.args[-1] for call in stage.call_args_list]
                self.assertNotIn("train",names)
                self.assertEqual(names[:2],["final-eval","diagnostics"])
                self.assertNotIn("efficiency",names)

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

    def test_paused_retry_and_handoff_preserve_run_and_evidence(self):
        with TemporaryDirectory() as root:
            remote=Path(root)/"test.git"
            subprocess.run(["git","init","--bare","-q",str(remote)],check=True)
            store=Registry(str(remote),branch="refs/heads/audit-cas")
            store.initialize()
            key="C-F-E6"
            before=store.claim(key,"first",approved_run="historic")
            lock={"run_id":"historic","weight_sha":"a"*64}
            checks=dict(before["completion_checks"],training=True)
            store.owned_update(key,"first",before["lease_id"],phase="blocked",
                               final_allowlist=lock, completion_checks=checks)
            self.assertRaises(Blocked,store.claim,key,"second")
            store.owned_update(key,"first",before["lease_id"],status="TODO",phase="blocked",
                               owner=None,lease_id=None,last_owner="first")
            self.assertRaises(Blocked,store.claim,key,"first")
            self.assertRaises(Blocked,store.retry,key,"second")
            store.retry(key,"first")
            resumed=store.claim(key,"first")
            self.assertEqual((resumed["run_id"],resumed["final_allowlist"],resumed["completion_checks"]),
                             ("historic",lock,checks))
            offered=store.owned_update(key,"first",resumed["lease_id"],status="TODO",phase="paused",
                                       owner=None,lease_id=None,handoff_to="second")
            self.assertRaises(Blocked,store.retry,key,"first")
            self.assertRaises(Blocked,store.accept_handoff,key,"third",offered)
            accepted=store.accept_handoff(key,"second",offered)
            self.assertEqual((accepted["run_id"],accepted["final_allowlist"],accepted["completion_checks"]),
                             ("historic",lock,checks))
            self.assertRaises(Blocked,store.accept_handoff,key,"second",offered)

    def test_resume_accepts_readme_commit_and_rejects_runtime_change(self):
        from visa_workspace.registry import process
        from visa_workspace.run_identity import training_revision
        from visa_workspace.spec import put
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            process(root,"init","-q")
            process(root,"config","user.name","Fixture")
            process(root,"config","user.email","fixture@example.invalid")
            (root/"visa_workspace").mkdir()
            runtime=root/"visa_workspace/train.py"
            runtime.write_text("pass")
            process(root,"add",".")
            process(root,"commit","-qm","initial code")
            original=process(root,"rev-parse","HEAD").stdout.strip()
            run=root/"run"
            pinned,tree=training_revision(run,original,root)
            put(run/"identity.json",dict(code_sha=pinned,training_tree=tree))
            (root/"README.md").write_text("dashboard")
            process(root,"add","README.md")
            process(root,"commit","-qm","update dashboard")
            self.assertEqual(training_revision(run,process(root,"rev-parse","HEAD").stdout.strip(),root),(pinned,tree))
            runtime.write_text("raise RuntimeError")
            process(root,"add",str(runtime))
            process(root,"commit","-qm","change runtime")
            changed=process(root,"rev-parse","HEAD").stdout.strip()
            self.assertRaises(Blocked,training_revision,run,changed,root)
            from visa_workspace.run_identity import source_tree
            put(root/"registry/training_console_compat.json",{original:[source_tree(changed,root)]})
            process(root,"add","registry/training_console_compat.json")
            process(root,"commit","-qm","approve exact presentation snapshot")
            approved=process(root,"rev-parse","HEAD").stdout.strip()
            self.assertEqual(training_revision(run,approved,root,expected=original),(pinned,tree))
            put(run/"identity.json",dict(code_sha=pinned,training_tree="tampered"))
            self.assertRaises(Blocked,training_revision,run,approved,root)

    def test_approved_legacy_bundle_import_preserves_identity_and_avoids_retraining(self):
        import torch
        from visa_workspace.evaluation import checkpoint_proof
        from visa_workspace.run_identity import import_verified_run
        from visa_workspace.spec import digest, put
        spec=SPECS["C-R0"]
        run_id="existing-valid-run"
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/"old"
            source.mkdir()
            manifest=dict(steps_per_epoch=200, dataset="CARGO", rows=[])
            manifest["sha256"]=digest(manifest)
            config="fixture: true\n"
            identity=dict(id=spec["id"], run_id=run_id, manifest_sha=manifest["sha256"],
                          resolved_config_sha=digest(config), spec_sha=digest(spec))
            path=source/"model_final.pth"
            torch.save(dict(model=torch.nn.Linear(2,1).state_dict(), identity=identity,
                epoch=120, step=24000, optimizer={}, lr_sched={}, warmup_sched={},
                grad_scaler={}, random_state={}, sampler_seed=0),path)
            proof_name="original.manifest.json"
            put(source/proof_name, dict(sha256=sha(path), epoch=120, step=24000, identity=identity))
            put(source/"identity.json", identity)
            put(source/"train_manifest.json", manifest)
            put(source/"provenance.json", dict(identity=identity))
            (source/"resolved.yaml").write_text(config, encoding="utf-8")
            _, final, _ = checkpoint_proof(source,spec,run_id,path.name,proof_name)
            put(source/"artifact_manifest.json", dict(lock=final,sha256={
                item.name:sha(item) for item in source.iterdir() if item != path}))
            approval=dict(run_id=run_id, checkpoint_sha=final["weight_sha"])
            copied=Path(tmp)/"copied"
            local=dict(reuse_runs={spec["id"]:dict(path=str(source),checkpoint=path.name,manifest=proof_name)})
            import_verified_run(spec,run_id,approval,local,copied)
            self.assertEqual(sha(copied/"E120.pth"),sha(path))
            self.assertEqual(read(copied/"identity.json"),identity)
            self.assertRaises(Blocked,import_verified_run,spec,run_id,
                              dict(approval,checkpoint_sha="0"*64),local,copied)
            (copied/"resolved.yaml").write_text("different",encoding="utf-8")
            self.assertRaises(Blocked,import_verified_run,spec,run_id,approval,local,copied)
            self.assertEqual((copied/"resolved.yaml").read_text(encoding="utf-8"),"different")

    def test_external_import_records_true_origin_and_passes_checkpoint_proof(self):
        import json
        import torch
        import yaml
        from visa_workspace import external
        from visa_workspace.evaluation import checkpoint_proof
        from visa_workspace.spec import digest
        spec=SPECS["C-R0"]
        steps=2
        with TemporaryDirectory() as tmp:
            code=Path(tmp)/"code"
            source=code/"logs"/"run"
            source.mkdir(parents=True)
            (code/"datasets"/"CARGO").mkdir(parents=True)
            weight=code/"init.pth"
            weight.write_bytes(b"init")
            config=yaml.safe_dump(dict(DATASETS=dict(NAMES=["CARGO"]),
                                       MODEL=dict(BACKBONE=dict(PRETRAIN_PATH="init.pth"))))
            (source/"config.yaml").write_text(config,encoding="utf-8")
            (source/"metrics.json").write_text("".join(
                json.dumps(dict(iteration=i,total_loss=1.0/(i+1),lr=.008))+"\n" for i in range(0,240)),encoding="utf-8")
            (source/"train.stdout.log").write_text("log\n",encoding="utf-8")
            checkpoint=source/"model_final.pth"
            torch.save(dict(model=torch.nn.Linear(2,1).state_dict(),completed_epochs=120,
                            completed_iterations=120*steps,optimizer={}),checkpoint)
            manifest=dict(dataset="CARGO",rows=[],steps_per_epoch=steps,images=4,identities=2)
            manifest["sha256"]=digest(manifest)
            approval=dict(disposition="verified_external",checkpoint_sha=sha(checkpoint),
                          external=dict(repository="owner/repo",commit="a"*40,notes=["fixture"]))
            local=dict(reuse_runs={spec["id"]:dict(path=str(source),code_root=str(code))})
            groups=[dict(freeze_status="normal",lr=.008,weight_decay=1e-4,names=["weight","bias"],numel=3,checkpoint_numel=3)]
            destination=Path(tmp)/"run"
            with patch("visa_workspace.external.dataset_inputs",return_value=((code/"datasets"/"CARGO").resolve(),steps)), \
                 patch("visa_workspace.datasets.train_manifest",return_value=manifest), \
                 patch("visa_workspace.external.inputs",return_value=(None,weight,steps)), \
                 patch("visa_workspace.external.optimizer_groups",return_value=groups), \
                 patch("visa_workspace.external.config_deviations",return_value=[dict(key="X",external=1,workspace=2)]):
                self.assertRaises(Blocked,external.import_external_run,spec,"run-1",
                                  dict(approval,checkpoint_sha="0"*64),local,destination)
                self.assertRaises(Blocked,external.import_external_run,SPECS["C-Z-PV8"],"run-1",approval,local,destination)
                # A dataset_root must be the folder the training log printed, and the locked one.
                moved=dict(reuse_runs={spec["id"]:dict(local["reuse_runs"][spec["id"]],dataset_root="data/CARGO")})
                with self.assertRaisesRegex(Blocked,"does not show"):
                    external.import_external_run(spec,"run-1",approval,moved,destination)
                (source/"train.stdout.log").write_text("data/CARGO\\CARGO\n",encoding="utf-8")
                with self.assertRaisesRegex(Blocked,"different dataset folder"):
                    external.import_external_run(spec,"run-1",approval,moved,destination)
                (source/"train.stdout.log").write_text("datasets/CARGO\\CARGO\n",encoding="utf-8")
                moved["reuse_runs"][spec["id"]]["dataset_root"]="datasets/CARGO"
                external.import_external_run(spec,"run-1",approval,moved,Path(tmp)/"moved")
                external.import_external_run(spec,"run-1",approval,local,destination)
            identity=read(destination/"identity.json")
            self.assertEqual(identity["source"],"external")
            self.assertEqual(identity["code_sha"],"owner/repo@"+"a"*40)
            self.assertEqual(identity["source_checkpoint_sha256"],sha(checkpoint))
            self.assertEqual((destination/"resolved.yaml").read_text(encoding="utf-8"),config)
            provenance=read(destination/"provenance.json")
            self.assertEqual(provenance["external"]["config_deviations"],[dict(key="X",external=1,workspace=2)])
            self.assertEqual(provenance["total_steps"],120*steps)
            rows=[json.loads(l) for l in (destination/"train.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["epoch"] for r in rows],list(range(1,121)))
            self.assertEqual(rows[0]["source_iteration"],steps-1)
            _, lock, _ = checkpoint_proof(destination,spec,"run-1")
            self.assertEqual(lock["identity"],identity)
            (destination/"provenance.json").unlink()
            self.assertRaises(Blocked,checkpoint_proof,destination,spec,"run-1")

    def test_sync_loader_keeps_requested_workers_with_fixed_seeding(self):
        from visa_workspace.train import SyncLoader, seed_worker
        serial=SyncLoader(0,dataset=list(range(4)),batch_size=2)
        self.assertEqual(serial.num_workers,0)
        self.assertFalse(serial.persistent_workers)
        parallel=SyncLoader(0,dataset=list(range(4)),batch_size=2,num_workers=8)
        self.assertEqual(parallel.num_workers,8)
        self.assertTrue(parallel.persistent_workers)
        self.assertIs(parallel.worker_init_fn,seed_worker)
        self.assertEqual(parallel.generator.initial_seed(),0)

    def test_training_workers_inherit_config_without_a_workspace_cap(self):
        from visa_workspace.train import training_workers
        for key in ("C-R0","L-R0"):
            spec=SPECS[key]
            self.assertEqual(training_workers(spec,{}),8)
            self.assertEqual(training_workers(spec,{"workers":0}),0)
            self.assertEqual(training_workers(spec,{"workers":64}),64)
            self.assertRaises(Blocked,training_workers,spec,{"workers":-1})
            self.assertRaises(Blocked,training_workers,spec,{"workers":True})

    def test_configured_training_workers_load_real_cpu_batches(self):
        import torch
        from visa_workspace.train import SyncLoader
        loader=SyncLoader(0,dataset=[{"images":i} for i in range(4)],batch_size=2,num_workers=2)
        loader.device=torch.device("cpu")
        self.assertEqual([row["images"].tolist() for row in loader],[[0,1],[2,3]])

    def test_efficiency_requires_explicit_zero_workers_for_the_shared_task(self):
        from visa_workspace.artifacts import benchmark
        from visa_workspace.benchmarking import benchmark_workers_valid
        self.assertTrue(benchmark_workers_valid({}))
        self.assertTrue(benchmark_workers_valid(dict(project_task="PROJECT-EFFICIENCY",num_workers=0)))
        self.assertFalse(benchmark_workers_valid(dict(project_task="PROJECT-EFFICIENCY")))
        self.assertFalse(benchmark_workers_valid(dict(num_workers=8)))
        cfg=SimpleNamespace(TEST=SimpleNamespace(NUM_WORKERS=8))
        with patch("visa_workspace.evaluation.load_model",return_value=(None,cfg)):
            self.assertRaisesRegex(Blocked,"require NUM_WORKERS=0",benchmark,SPECS["L-R0"],Path("."),
                                   Path("fixture.pth"),dict(identity={}),lock_device=False)

    def test_external_epoch_log_requires_every_epoch_end(self):
        import json
        from visa_workspace.external import epoch_log
        with TemporaryDirectory() as tmp:
            metrics=Path(tmp)/"metrics.json"
            lines=[json.dumps(dict(iteration=i,total_loss=1.0,lr=.1))+"\n" for i in range(1,240,2)]
            metrics.write_text("".join(lines),encoding="utf-8")
            self.assertEqual(len(epoch_log(metrics,2)),120)
            metrics.write_text("".join(l for i,l in zip(range(1,240,2),lines) if i != 41),encoding="utf-8")
            self.assertRaises(Blocked,epoch_log,metrics,2)

    def test_external_readiness_needs_origin_and_rejects_frozen(self):
        from visa_workspace import workspace
        entry=dict(disposition="verified_external",checkpoint_sha="a"*64,external=dict(repository="r"))
        with patch("visa_workspace.workspace.approval_for",return_value=entry):
            self.assertIn("repository and commit",workspace.readiness(SPECS["C-R0"],{}))
        entry["external"]["commit"]="b"*40
        with patch("visa_workspace.workspace.approval_for",return_value=entry):
            self.assertIn("repository and commit",workspace.readiness(SPECS["C-Z-PV8"],{}))
            with patch("visa_workspace.workspace.inputs",return_value=None):
                self.assertIsNone(workspace.readiness(SPECS["C-R0"],{}))

    def test_results_bundle_hashes_raw_git_bytes_and_rejects_conflicts(self):
        from visa_workspace.registry import process
        from visa_workspace.results import remote_bundle, stage_artifacts
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"local"
            folder.mkdir()
            cfg=folder/"resolved.yaml"
            original=b"fixture: true\r\n"
            cfg.write_bytes(original)
            process(root,"init","-q")
            process(root,"config","user.name","Fixture")
            process(root,"config","user.email","fixture@example.invalid")
            (root/".gitattributes").write_text("/results/runs/** -text -eol\n",encoding="utf-8")
            spec=SPECS["C-R0"]
            lock={"run_id":"fixture"}
            stage_artifacts(root,spec,folder,lock)
            process(root,"add",".gitattributes","results")
            process(root,"commit","-qm","original evidence")
            with (patch("visa_workspace.results.ROOT",root), patch("visa_workspace.results.RESULTS",root/"results"),
                  patch("visa_workspace.run_identity.ROOT",root)):
                self.assertEqual(remote_bundle(spec,lock,ref="HEAD")["resolved.yaml"],original)
                cfg.write_bytes(b"fixture: false\r\n")
                self.assertRaises(Blocked,stage_artifacts,root,spec,folder,lock)
                central=next((root/"results").rglob("resolved.yaml"))
                self.assertEqual(central.read_bytes(),original)
                central.write_bytes(b"tampered")
                process(root,"add","results")
                process(root,"commit","-qm","tampered evidence")
                self.assertRaises(Blocked,remote_bundle,spec,lock,ref="HEAD")

    def test_stale_is_metadata_not_a_fourth_state(self):
        from visa_workspace.registry import stale
        row=dict(status="RUNNING",heartbeat_at="2026-11-28T00:00:00+00:00")
        self.assertFalse(stale(row,"2026-11-28T23:59:59+00:00"))
        self.assertTrue(stale(row,"2026-11-29T00:00:00+00:00"))
        self.assertEqual(row["status"],"RUNNING")

    def test_report_provenance_and_zip_use_portable_metadata(self):
        from zipfile import ZipFile
        from visa_workspace.render import render_legacy as render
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
    def test_top_k_and_group_capacities_in_mixed_view_forward(self):
        import gc
        import torch
        from visa_workspace.model import build, resolved, routers
        old, new = SPECS["L-R0"], SPECS["L-R0-OFFICIAL"]
        self.assertEqual({key for key in old if old[key] != new[key]},
                         {"id","model_id","label","expert_top_k"})
        a, b = [resolved(spec, device="cpu", classes=2) for spec in (old,new)]
        self.assertEqual(a.dump().replace("TOP_K: 2", "TOP_K: 3"),b.dump())
        for wrong in (dict(old,expert_top_k=3),dict(new,expert_top_k=2),dict(new,experts=4)):
            self.assertRaises(Blocked,resolved,wrong)
        threads=torch.get_num_threads()
        torch.set_num_threads(min(threads,2))
        try:
            asymmetric = [SPECS[PV622], SPECS[JX747], SPECS[PV747]]
            fixtures = [(old, a), (new, b)]
            fixtures.extend((spec, resolved(spec, device="cpu", classes=2)) for spec in asymmetric)
            for spec, cfg in fixtures:
                model=build(spec,cfg).eval()
                observed={}
                dispatched={}
                for group, router in routers(model.backbone).items():
                    router.register_forward_hook(lambda _, args, result, tag=group: observed.update({tag:result}))
                banks={"shared":model.backbone.share_experts,"aerial":model.backbone.sky_experts,
                       "ground":model.backbone.ground_experts}
                sizes = spec.get("experts_per_group", [spec["experts"]] * 3)
                self.assertEqual([len(bank) for bank in banks.values()], sizes)
                self.assertEqual([r.num_experts for r in routers(model.backbone).values()], sizes)
                for group, bank in banks.items():
                    counts=[0]*len(bank)
                    dispatched[group]=counts
                    def count_inputs(module, args, group_counts=counts):
                        group_counts[module._fixture_expert_index] += len(args[0])
                    for idx, expert in enumerate(bank):
                        expert._fixture_expert_index=idx
                        expert.register_forward_pre_hook(count_inputs)
                with torch.inference_mode():
                    output=model(dict(images=torch.rand(4,3,256,128)*255,
                        camids=torch.tensor([0,1,0,1]),viewids=["Aerial","Ground","Aerial","Ground"]))
                self.assertEqual(set(observed),{"shared","aerial","ground"})
                for group,(weights,indices,_) in observed.items():
                    k=spec["expert_top_k"]
                    self.assertEqual(tuple(indices.shape),(4 if group=="shared" else 2,k))
                    self.assertTrue(all(len(set(row))==k for row in indices.tolist()))
                    self.assertEqual(dispatched[group],torch.bincount(indices.flatten(),minlength=len(banks[group])).tolist())
                    torch.testing.assert_close(weights.sum(-1),torch.ones(len(weights)))
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(tuple(output.shape),(4,1536))
                del model
                gc.collect()
        finally:
            torch.set_num_threads(threads)

    def test_effective_configs_and_allowed_differences(self):
        from visa_workspace.model import resolved
        for spec in SPECS.values():
            cfg=resolved(spec)
            self.assertEqual(cfg.MODEL.BACKBONE.EXPERTS,spec["experts"])
            self.assertEqual(cfg.MODEL.BACKBONE.TOP_K,spec["expert_top_k"])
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
                     if line[:2] in ("+ ","- ") and not line[2:].lstrip().startswith("- ")}
            self.assertLessEqual(changed,{"EXPERTS","EXPERTS_PER_GROUP","PRETRAINED_LR_FACTOR","VIEW_TOKEN_LR_FACTOR","WORKSPACE_PV","TOP_K"} | (
                {"LOCAL_BRANCH","PART_NUM","PART_DIV_WEIGHT","VIEW_ADV","ENABLED","WEIGHT","GRL_SCALE"}
                if spec["id"] in (PARTS, LAGPER_PARTS) else set()))

    def test_parts_branch_skips_experts_and_trains_the_view_adversary(self):
        import torch
        from fastreid.utils.events import EventStorage
        from visa_workspace.model import build, resolved, routers
        for spec, control in ((SPECS[LAGPER_PARTS], SPECS["L-F-PV4"]), (SPECS[PARTS], SPECS["C-F-PV4"])):
            self.assertEqual({key for key in spec if spec[key] != control.get(key)},
                             {"id", "model_id", "label", "local_branch", "part_count",
                              "part_diversity_weight", "view_adversarial_weight"})
        self.assertNotIn("VIEW_ADV", resolved(control).MODEL.LOSSES)
        previous = torch.get_num_threads()
        torch.set_num_threads(min(previous, 2))
        try:
            torch.manual_seed(0)
            model = build(spec, resolved(spec, classes=2, device="cpu"))
            called = []
            for router in routers(model.backbone).values():
                router.register_forward_hook(lambda *_: called.append(True))
            batch = dict(images=torch.rand(4, 3, 256, 128)*255, camids=torch.tensor([0, 1, 0, 1]),
                         viewids=["Aerial", "Ground"]*2, targets=torch.tensor([0, 0, 1, 1]))
            with EventStorage():
                losses = model.train()(dict(batch, images=batch["images"].clone()))
            self.assertLessEqual({"loss_part_div", "loss_view_adv"}, losses.keys())
            sum(losses.values()).backward()
            for parameter in (model.backbone.part_queries, model.view_adv_head[0].weight):
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
            with torch.inference_mode():
                output = model.eval()(batch)
            self.assertEqual(tuple(output.shape), (4, 1536))
            self.assertTrue(torch.isfinite(output).all())
            self.assertFalse(called)
        finally:
            torch.set_num_threads(previous)

    def test_real_optimizer_and_training_components_for_all_configs(self):
        import gc
        import torch
        from fastreid.solver.build import build_lr_scheduler, build_optimizer
        from visa_workspace.model import VIEW_TOKENS, build, frozen_names, optimizer_evidence, resolved
        from visa_workspace.settings import research_lock
        previous = torch.get_num_threads()
        torch.set_num_threads(min(previous, 2))
        try:
            for spec in SPECS.values():
                with self.subTest(model=spec["id"]):
                    cfg=resolved(spec, device="cpu", classes=4)
                    model=build(spec,cfg)
                    optimizer,wrapper=build_optimizer(cfg,model)
                    groups=optimizer_evidence(cfg,model,optimizer,wrapper)
                    rates={name: group["lr"] for group in groups for name in group["names"]}
                    expected_view_lr = 0.0016 if spec["initialization"] == "E240" else 0.008
                    self.assertEqual({rates[name] for name in VIEW_TOKENS}, {expected_view_lr})
                    if spec["frozen"]:
                        self.assertFalse(set(frozen_names(model)) & rates.keys())
                    else:
                        self.assertEqual({rates[name] for name in frozen_names(model)},
                                         {cfg.SOLVER.BASE_LR*spec["pretrained_lr_factor"]})
                    steps=research_lock()["datasets"][spec["dataset"]]["steps_per_epoch"]
                    self.assertTrue(build_lr_scheduler(cfg,optimizer,steps))
                    self.assertEqual(cfg.DATALOADER.SAMPLER_TRAIN,"NaiveIdentitySampler")
                    self.assertEqual(cfg.MODEL.LOSSES.NAME,("CrossEntropyLoss","TripletLoss"))
                    del model,optimizer,wrapper
                    gc.collect()
        finally:
            torch.set_num_threads(previous)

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

    def test_e6_e7_full_and_frozen_forward_backward_integration(self):
        import gc
        import torch
        from fastreid.utils.events import EventStorage
        from visa_workspace.model import VIEW_TOKENS, build, frozen_names, resolved, routers
        previous = torch.get_num_threads()
        torch.set_num_threads(min(previous, 2))
        try:
            for key in ("C-F-E6", "C-F-E7", "L-F-E7", "C-F-FULL", "L-Z-FULL"):
                with self.subTest(model=key):
                    spec = SPECS[key]
                    torch.manual_seed(0)
                    model = build(spec, resolved(spec, classes=2, device="cpu"))
                    detached = []
                    model.backbone.share_gcn.register_forward_pre_hook(
                        lambda _, args: detached.append(not args[0].requires_grad and not args[1].requires_grad))
                    model.train()
                    batch = dict(images=torch.rand(4,3,256,128)*255, camids=torch.tensor([0,1,0,1]),
                                 viewids=["Aerial","Ground","Aerial","Ground"], targets=torch.tensor([0,0,1,1]))
                    if spec.get("dmgf"):
                        depth = torch.rand(4,1,256,128)
                        mask = torch.ones((4,5,256,128),dtype=torch.bool)
                        batch.update(pilot_depth=depth, pilot_mask=mask)
                    with EventStorage():
                        losses = model(batch)
                    self.assertTrue(losses and all(torch.isfinite(x) for x in losses.values()))
                    sum(losses.values()).backward()
                    self.assertTrue(detached)
                    self.assertEqual(any(detached), not bool(spec.get("dmgf")))
                    if spec.get("dmgf"):
                        module = model.backbone.dmgf
                        self.assertEqual(module.depth_graph.rpb.shape[-1], 19 if key.startswith("C") else 23)
                        for parameter in (module.rgb_down.weight, module.depth_encoder[0].weight,
                                          module.depth_graph.q.weight, module.gates["INV"].fc2.weight):
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                            self.assertGreater(parameter.grad.abs().sum().item(), 0)
                        for router in routers(model.backbone).values():
                            self.assertIsInstance(router.gate, torch.nn.Linear)
                        model.eval()
                        with torch.inference_mode():
                            features = model(dict(batch, images=batch["images"].clone()))
                        self.assertEqual(features.shape, (4,1536))
                        self.assertTrue(torch.isfinite(features).all())
                    if spec["e6"]:
                        self.assertEqual(tuple(model.backbone.workspace_fallback.shape),(4,2))
                    if spec["e7"]:
                        for router in routers(model.backbone).values():
                            self.assertTrue(torch.isfinite(router.gate[0].weight.grad).all())
                    if spec["frozen"]:
                        named = dict(model.named_parameters())
                        self.assertTrue(all(named[name].grad is None for name in frozen_names(model)))
                        self.assertTrue(all(named[name].grad.abs().sum() > 0 for name in VIEW_TOKENS))
                    del model, losses
                    gc.collect()
        finally:
            torch.set_num_threads(previous)

    def test_tail_log_preserved_when_resuming_latest_checkpoint(self):
        from visa_workspace.train import recover_log
        with TemporaryDirectory() as directory:
            root=Path(directory)
            path=root/"train.jsonl"
            complete=b'{"epoch": 1}\n{"epoch": 2}\n'
            interrupted=complete+b'{"epoch": 3}\n{"epoch": '
            path.write_bytes(interrupted)
            recover_log(root,2)
            self.assertEqual(path.read_bytes(),complete)
            self.assertEqual(next((root/"attempts").iterdir()).read_bytes(),interrupted)
            self.assertRaises(Blocked,recover_log,root,4)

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
