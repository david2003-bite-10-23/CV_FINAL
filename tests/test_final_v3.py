import unittest
from unittest.mock import patch

import torch
from torch import nn

from visa_workspace.final_v3.dashboard import rolling_handoff_display, validate_public
from visa_workspace.final_v3.gates import require_ready
from visa_workspace.final_v3.afm import AFM, mask_stage
from visa_workspace.final_v3.model import GradientReverse, copy_head, tensor_hash
from visa_workspace.final_v3.runtime import check_fixed, v3_resolved, verify_optimizer
from visa_workspace.final_v3.mapper import DualResidualMapper
from visa_workspace.final_v3.memory_bank import MemoryBank
from visa_workspace.final_v3.trainer import AlignmentState
from visa_workspace.registry import Registry
from visa_workspace.settings import Blocked
from visa_workspace.spec import ARCHIVED_FROM_ACTIVE, ROOT, SPECS, V3_MAIN, V3_SPECS, digest, read, sha


class FinalV3(unittest.TestCase):
    def test_rolling_handoff_displays_sealed_progress_and_fixed_link(self):
        state = dict(status="TODO", phase="handoff_available", owner=None, current_epoch=64, target_epoch=120,
            rolling_handoff=dict(epoch=64, resume_epoch=65, anonymous_download_verified=True,
                repo_id="team/model", revision="a"*40, path="resume/E064"))
        phase, link, progress = rolling_handoff_display(state)
        self.assertEqual((phase, progress), ("等待他人繼續訓練", "64/120"))
        self.assertIn("https://huggingface.co/team/model/tree/"+"a"*40, link)
        self.assertIsNone(rolling_handoff_display(dict(state, status="RUNNING", owner="teammate")))
        self.assertEqual(rolling_handoff_display(dict(state, current_epoch=65))[1], "否")

    def test_matrix_preserves_legacy(self):
        self.assertEqual(len(SPECS), 22)
        self.assertEqual(len(V3_SPECS), 12)
        self.assertEqual(len(V3_MAIN), 16)
        self.assertFalse(set(V3_SPECS) & set(SPECS))
        self.assertEqual(len(ARCHIVED_FROM_ACTIVE), 7)
        for key, spec in V3_SPECS.items():
            self.assertEqual(spec, read(ROOT/f"registry/experiments/{key}.json"))
            self.assertTrue(spec["amp"] and spec["activation_checkpointing"])
            self.assertEqual(spec["methods"], ["plain"])
            self.assertEqual(read(ROOT/"registry/v3/tasks.json")["models"][key]["spec_sha"], digest(spec))
            require_ready(spec)
            Registry.require_claim_enabled(key)
            self.assertEqual(v3_resolved(spec, device="cpu").MODEL.LOSSES.TRI.NORM_FEAT, spec["frozen"])
            if spec["frozen"]:
                with self.assertRaises(Blocked):
                    require_ready({k: v for k, v in spec.items() if k != "triplet_norm_feat"})
            else:
                self.assertNotIn("triplet_norm_feat", spec)
            with self.assertRaises(Blocked):
                require_ready(spec | {"activation_checkpointing": False})

    def test_readme_exclusions_and_history(self):
        body = (ROOT/"README.md").read_text(encoding="utf-8")
        validate_public(body)
        for forbidden in ARCHIVED_FROM_ACTIVE | {"M06", "M07", "M09", "M11", "αQE", "re-ranking"}:
            with self.assertRaises(ValueError):
                validate_public(body+"\n"+forbidden)
        for value in ("正式訓練 Checklist", "三模組消融", "Frozen 比較", "獨立 Efficiency Table"):
            self.assertIn(value, body)
        baseline = read(ROOT/"registry/v3/source_snapshot.json")
        generated = {"registry/snapshot.json", "results/MASTER_RESULTS.csv"}
        for filename, value in baseline.items():
            path = filename.removeprefix("base:")
            # The source snapshot pins historical inputs, including tables that now regenerate.
            if filename.startswith("base:") and path not in generated:
                self.assertEqual(sha(ROOT/path), value)
        self.assertIn("### 歷史 Plain\n", body)
        self.assertIn("### 新版正式 Plain\n", body)
        self.assertIn("L-F-JX747", SPECS)
        with self.assertRaises(Blocked):
            Registry.require_claim_enabled("L-F-JX747")

    def test_grl_gradient_and_identity_mapper(self):
        torch.manual_seed(0)
        head = nn.Sequential(nn.Linear(768,256), nn.ReLU(), nn.Linear(256,2))
        h = torch.randn(4,768,requires_grad=True)
        targets = torch.tensor([0,1,0,1])
        ce = nn.CrossEntropyLoss()
        params = (h, *head.parameters())
        plain = torch.autograd.grad(.1*ce(head(h),targets),params)
        adversarial = torch.autograd.grad(.1*ce(head(GradientReverse.apply(h)),targets),params)
        self.assertTrue(torch.equal(plain[0], -adversarial[0]))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(plain[1:],adversarial[1:],strict=True)))
        mapper = DualResidualMapper()
        self.assertTrue(torch.equal(mapper(h,targets==0),h))
        self.assertNotEqual(mapper.aerial.fc1.weight.data_ptr(), mapper.ground.fc1.weight.data_ptr())

    def test_bank_resume_rejects_other_run(self):
        class Model:
            step = 0
            banks = {k:MemoryBank([0,1],"manifest","formal:"+k,"A","cpu") for k in ("H","F")}
        model = Model()
        adapter = AlignmentState(model)
        state = adapter.state_dict()
        adapter.load_state_dict(state)
        self.assertNotEqual(model.banks["H"].data["mean"].data_ptr(), model.banks["F"].data["mean"].data_ptr())
        state["banks"]["F"]["run"] = "other"
        with self.assertRaises(ValueError):
            adapter.load_state_dict(state)

    def test_b2_head_seed_and_untouched_source(self):
        class Head(nn.Sequential):
            def reset_parameters(self):
                nn.init.normal_(self[0].weight, std=.001)
                self[1].reset_parameters()

        donor = Head(nn.Linear(12, 4, bias=False), nn.BatchNorm1d(4))
        donor[1].running_mean.fill_(1.)
        rng = torch.get_rng_state()
        h, f = copy_head(donor, 1741), copy_head(donor, 1742)
        with torch.random.fork_rng(devices=[]):
            reference = Head(nn.Linear(12, 4, bias=False), nn.BatchNorm1d(4))
            torch.random.default_generator.manual_seed(1741)
            reference.reset_parameters()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(reference[0].weight, h[0].weight))
        self.assertFalse(torch.equal(h[0].weight, f[0].weight))
        self.assertEqual(int(torch.count_nonzero(h[1].running_mean)), 0)
        self.assertEqual(int(torch.count_nonzero(donor[1].running_mean)), 4)
        self.assertNotEqual(h[0].weight.data_ptr(), f[0].weight.data_ptr())

    def test_afm_pilot_equation_preserves_norm_and_zero_rows(self):
        layer = AFM(8)
        g, v = torch.randn(5, 8), torch.randn(5, 8)
        g[0].zero_()
        rms = ((g.square().mean(-1) + v.square().mean(-1))/2 + 1e-6).sqrt()[:, None]
        logits = layer.last(torch.nn.functional.gelu(layer.first(torch.cat((g/rms, v/rms), dim=1))))
        draft = g * (.8 + .2 * logits.sigmoid())
        expected = draft * g.norm(dim=-1, keepdim=True) / draft.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        actual = mask_stage(g, v, layer)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.norm(dim=1), g.norm(dim=1))

    def test_frozen_optimizer_rejects_wrong_lr_membership_and_changed_tensor(self):
        model = nn.Module()
        model.register_parameter("afm", nn.Parameter(torch.ones(2)))
        model.register_parameter("fixed", nn.Parameter(torch.ones(2), requires_grad=False))
        origin = {"afm": {"origin":"new/task"}, "fixed": {"origin":"pretrained/direct"}}
        model.frozen_encoder = ["fixed"]
        origin["fixed"]["sha256"] = tensor_hash(model.fixed)
        check_fixed(model, origin)
        with torch.no_grad():
            model.fixed.add_(1)
        with self.assertRaisesRegex(Blocked, "Frozen encoder mutated"):
            check_fixed(model, origin)
        for params, groups in (
            ([model.afm], [{"names":["afm"], "lr":.0016, "weight_decay":0.}]),
            ([model.afm, model.fixed], [{"names":["afm"], "lr":.008, "weight_decay":0.}]),
            ([model.fixed], []),
        ):
            opt = torch.optim.SGD(params, lr=.008)
            with (
                patch("visa_workspace.final_v3.runtime.build_optimizer", return_value=(opt, None)),
                patch("visa_workspace.final_v3.runtime.optimizer_evidence", return_value=groups),
            ):
                with self.assertRaises(Blocked):
                    verify_optimizer(model, None, {}, origin)

    def test_publish_stages_keep_evaluation_identity(self):
        from visa_workspace.final_v3 import operator, publish
        source = (ROOT/"visa_workspace/final_v3/operator.py").read_text(encoding="utf-8")
        self.assertNotIn("publish", source)
        self.assertNotIn("publish.py", operator.evaluation_identity.__code__.co_consts)
        with self.assertRaises(SystemExit):
            publish.main(["download", "--id", "C-F-AFM-GRL-ALIGN", "--settings", "local.yaml"])
        session = publish.V3Session.__new__(publish.V3Session)
        session.local, session.key, session.row = {}, "C-F-AFM-GRL-ALIGN", {"run_id": "r"}
        with patch("visa_workspace.final_v3.publish.read", return_value=None):
            with self.assertRaisesRegex(Blocked, "Run Plain"):
                publish.upload(session)
        lock = {"evaluator_sha": "new"}
        session.row["final_allowlist"] = {"evaluator_sha": "old"}
        with (patch("visa_workspace.final_v3.publish.read", return_value=[{}]),
              patch("visa_workspace.workspace.official_weight", return_value=("w", lock, None, False)) as weight):
            with self.assertRaisesRegex(Blocked, "committed final evaluation lock"):
                publish.upload(session)
        self.assertEqual(weight.call_args.kwargs, {"verify_evaluator": False})
        with patch("pathlib.Path.is_file", return_value=False):
            with self.assertRaisesRegex(Blocked, "Upload the E120 weight"):
                publish.sync(session)

    def test_reproduce_compare_requires_every_protocol_within_tolerance(self):
        from visa_workspace.final_v3.reproduce import compare
        committed = {"AG": dict(rank1_pct=68.75, map_pct=53.42), "GA": dict(rank1_pct=57.94, map_pct=55.22)}
        rows, match = compare({"AG": dict(rank1_pct=68.75, map_pct=53.4198), "GA": dict(rank1_pct=57.94, map_pct=55.22)},
                              committed)
        self.assertTrue(match)
        self.assertEqual([r["protocol"] for r in rows], ["AG", "GA"])
        _, match = compare({"AG": dict(rank1_pct=68.75, map_pct=53.40), "GA": dict(rank1_pct=57.94, map_pct=55.22)},
                           committed)
        self.assertFalse(match)
        with self.assertRaisesRegex(Blocked, "protocols differ"):
            compare({"AG": dict(rank1_pct=68.75, map_pct=53.42)}, committed)

if __name__ == "__main__":
    unittest.main()
