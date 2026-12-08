import unittest

import torch
from torch import nn

from visa_workspace.final_v3.dashboard import validate_public
from visa_workspace.final_v3.gates import require_ready
from visa_workspace.final_v3.model import GradientReverse
from visa_workspace.final_v3.mapper import DualResidualMapper
from visa_workspace.final_v3.memory_bank import MemoryBank
from visa_workspace.final_v3.trainer import AlignmentState
from visa_workspace.settings import Blocked
from visa_workspace.spec import ARCHIVED_FROM_ACTIVE, ROOT, SPECS, V3_MAIN, V3_SPECS, digest, read, sha


class FinalV3(unittest.TestCase):
    def test_matrix_preserves_legacy(self):
        self.assertEqual(len(SPECS), 22)
        self.assertEqual(len(V3_SPECS), 12)
        self.assertEqual(len(V3_MAIN), 16)
        self.assertFalse(set(V3_SPECS) & set(SPECS))
        self.assertEqual(len(ARCHIVED_FROM_ACTIVE), 6)
        for key, spec in V3_SPECS.items():
            self.assertEqual(spec, read(ROOT/f"registry/experiments/{key}.json"))
            self.assertTrue(spec["amp"] and spec["activation_checkpointing"])
            self.assertEqual(spec["methods"], ["plain"])
            self.assertEqual(read(ROOT/"registry/v3/tasks.json")["models"][key]["spec_sha"], digest(spec))
            with self.assertRaises(Blocked):
                require_ready(spec)
            with self.assertRaises(Blocked):
                require_ready(spec | {"activation_checkpointing": False})

    def test_readme_exclusions_and_history(self):
        body = (ROOT/"README.md").read_text(encoding="utf-8")
        validate_public(body)
        for forbidden in ARCHIVED_FROM_ACTIVE | {"M06", "M07", "M09", "αQE", "re-ranking"}:
            with self.assertRaises(ValueError):
                validate_public(body+"\n"+forbidden)
        for value in ("正式訓練 Checklist", "三模組消融", "Frozen 比較", "獨立 Efficiency Table"):
            self.assertIn(value, body)
        baseline = read(ROOT/"registry/v3/source_snapshot.json")
        for filename, value in baseline.items():
            if filename.startswith("base:"):
                self.assertEqual(sha(ROOT/filename.removeprefix("base:")), value)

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


if __name__ == "__main__":
    unittest.main()
