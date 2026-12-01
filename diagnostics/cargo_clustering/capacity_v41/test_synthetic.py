"""Synthetic-only regression checks. No CARGO paths or checkpoints are opened."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from safetensors.torch import save_file
import torch

import entry
from numerics import Blocks, reconstruction, routing, spherical, top2, unit
from output import publish
from runtime import controls
from study import capacity, geometry, nearest, reference, silhouette, structure


class FixedTop2Test(TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = unit(rng.normal(size=(80, 8)).astype("f4"))
        self.y = unit(rng.normal(size=(32, 8)).astype("f4"))
        self.blocks = Blocks(np.repeat(np.arange(16), 2), 42)

    def test_reconstruction(self):
        c = np.eye(2, dtype="f4")
        x = unit(np.array([[1, 1], [1, 0]], dtype="f4"))
        a, proof = reconstruction(x, c, 1)
        b, _ = reconstruction(x, c, 10)
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(a[0], (1 - 2 ** -.5) ** 2, places=6)
        self.assertEqual(a[1], 0)
        self.assertEqual(proof["oracle"]["mean"], np.mean(a))
        d, proof = reconstruction(x, c[[0,0]], 1)
        self.assertEqual(proof["degenerate"], len(x))
        self.assertTrue(np.all(d >= 0))
        _, opposite = reconstruction(np.array([[0, 1]], dtype="f4"),
                                     np.array([[1, 0], [-1, 0]], dtype="f4"), 1)
        self.assertEqual(opposite["zero_recon"], 1)
        self.assertIsNone(opposite["angular"])
        with self.assertRaises(ValueError):
            unit(np.zeros((1, 2)))

    def test_routing_and_fitting_order(self):
        fit = np.repeat([[2, 0]], 10, axis=0)
        held = np.repeat([[1, 0]], 32, axis=0)
        weights = dict(fit=np.repeat([[.9,.1]], 10, axis=0), held=np.repeat([[.8,.2]], 32, axis=0))
        result = routing(fit, held, 3, self.blocks, weights)
        self.assertEqual(result["fit"]["ranked"], [0, 2, 1])
        self.assertEqual(result["coverage"][1]["slot"], .5)
        self.assertEqual(result["coverage"][1]["pair"], 0)
        self.assertAlmostEqual(result["coverage"][1]["weight"], .2)
        self.assertEqual(result["coverage"][-1]["pair"], 1)
        np.testing.assert_array_equal(top2(np.zeros((2,3))), [[0,1],[0,1]])
        with self.assertRaises(ValueError):
            routing(fit, np.zeros((32,2), dtype=int), 3, self.blocks)

    def test_structure_and_capacity(self):
        x, y = (torch.as_tensor(z) for z in (self.x, self.y))
        c, proof = spherical(x, 4, 42, starts=2)
        self.assertEqual(len(proof["starts"]), 2)
        np.testing.assert_allclose(c.norm(dim=1), 1, atol=1e-6)
        meta = np.array([[i//2, i%2, i%2] for i in range(len(y))])
        near = nearest(x,y,8)
        full, labels = geometry(x, y, meta, meta, c.numpy(), near, 8)
        np.testing.assert_allclose(full["silhouette"]["mean"], silhouette(y, labels, 4, 32)["silhouette"]["mean"],
                                   atol=1e-6)
        self.assertEqual(near.shape, (len(y), 50))
        self.assertEqual(len(reference(x, y, 42, 32)), 5)
        ctrl, projected = structure(self.x, self.y, 42)
        self.assertEqual(projected.shape, (len(y), 2))
        self.assertEqual(len(ctrl["gmm"]), 4)
        values = np.linspace(.5, 1., len(y))
        result = capacity({1:values+1,2:values+.2,4:values,6:values-.1,8:values-.09}, self.blocks, [2,4,6,8])
        self.assertEqual(result["gain_threshold"]["0.95"], 6)
        self.assertLess(next(r for r in result["comparisons"] if r["start"]==6)["delta"], 0)

    def test_linear_replay_and_private_bundle(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            w = torch.arange(32, dtype=torch.float32).reshape(4,8) / 32
            b = torch.linspace(0, 1, 4)
            logits = torch.nn.functional.linear(torch.as_tensor(self.y), w, b)
            scores, ids = logits.topk(2)
            cache = np.zeros(len(self.y), dtype=[("z","f4",(8,)), ("logits","f4",(4,)),
                ("probs","f4",(4,)), ("ids","i2",(2,)), ("weights","f4",(2,))])
            cache["z"], cache["logits"], cache["probs"] = self.y, logits, logits.softmax(1)
            cache["ids"], cache["weights"] = ids, scores.softmax(1)
            path = out / "fake.safetensors"
            name = "backbone.share_router.gate."
            save_file({name+"weight":w, name+"bias":b}, path)
            self.assertEqual(entry.raw_router(cache,path,"shared")["replay_max_abs"], 0)
            cache["logits"][0,0] += 1
            with self.assertRaises(ValueError):
                entry.raw_router(cache,path,"shared")
            manifest = dict(status="PAUSED", stages=dict.fromkeys(entry.GROUPS,"PENDING"), seed=42)
            (out / "excluded_private.json").write_text("{}", encoding="utf-8")
            report, bundle = publish(out, manifest, [], None)
            self.assertIn("PAUSED", report.read_text(encoding="utf-8"))
            with ZipFile(bundle) as zip_file:
                self.assertEqual(zip_file.namelist(), ["report.md"])

    def test_group_resume_and_populated_report(self):
        x = np.concatenate((self.x, self.y))
        meta = np.array([[str(i//2), str(i%3), "Ground", "fit" if i<len(self.x) else "held"]
                         for i in range(len(x))])
        w = torch.eye(8)
        b = torch.zeros(8)
        logits = torch.as_tensor(x)
        scores, ids = logits.topk(2)
        cache = np.zeros(len(x), dtype=[("z","f4",(8,)), ("logits","f4",(8,)),
            ("probs","f4",(8,)), ("ids","i2",(2,)), ("weights","f4",(2,))])
        cache["z"], cache["logits"], cache["probs"] = x, logits, logits.softmax(1)
        cache["ids"], cache["weights"] = ids, scores.softmax(1)
        args = SimpleNamespace(device="cpu", chunk=16)
        counts = dict(fit=50, held=24)
        progress = SimpleNamespace(advance=lambda *args, **kwargs: None)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "synthetic.safetensors"
            prefix = "backbone.ground_router.gate."
            save_file({prefix+"weight":w, prefix+"bias":b}, path)
            info = dict(weight_file=path, experts=8)
            target = out / "C02" / "ground"
            with patch.object(entry, "MS", (1,2,4)):
                done = entry.compute_group(target, cache, meta, info, "ground", args, progress, counts)
                with patch.object(entry, "spherical", side_effect=AssertionError("unexpected refit")):
                    self.assertEqual(entry.compute_group(target, cache, meta, info, "ground", args, progress, counts), done)
            entry.put(target / "complete.json", done)
            manifest = dict(status="PAUSED", stages=dict(shared="PENDING", aerial="PENDING", ground="DONE"), seed=42)
            report, bundle = publish(out, manifest, [], None)
            self.assertIn("Nearest-2 D", report.read_text(encoding="utf-8"))
            with ZipFile(bundle) as zipped:
                self.assertIn("figures/ground_capacity.png", zipped.namelist())
                self.assertIn("router_coverage.csv", zipped.namelist())
                self.assertFalse(any(n.endswith((".npz", ".safetensors")) for n in zipped.namelist()))

    def test_native_worker_interrupt_removes_temporary_files(self):
        def interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt

        with TemporaryDirectory() as folder:
            path = Path(folder)
            with self.assertRaises(KeyboardInterrupt):
                controls(self.x, self.y, 42, path, 1, SimpleNamespace(advance=interrupt))
            self.assertEqual(list(path.iterdir()), [])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with entry.threadpool_limits(limits=1):
        main()
