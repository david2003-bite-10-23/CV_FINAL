"""CPU checks for variant isolation, numeric equivalence and resumability."""

import gc
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from fastreid.data import build as loader
from fastreid.modeling import build_model
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.env import RandomState, seed_all_rng
from fastreid.utils.events import EventStorage
from pilot_data import read_frozen_split, write_json
from pilot_experiments import actual_balance, apply_experiment, router_groups, spatial_top64
from run_pilot import BASE, RUNS, SHARED, STEPS, PilotTrainer, config, training_dataset


def error(actual, expected):
    delta = (actual.float() - expected.float()).abs()
    floor = expected.float().abs().clamp_min(1e-6)
    return dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                max_rel=float((delta/floor).max()))


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    return error(actual, expected)


def fingerprint(model, excluded=()):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if any(part in name for part in excluded):
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_batch(cfg, manifest):
    dataset = training_dataset(cfg, manifest)
    groups = {}
    for i, row in enumerate(manifest['train']):
        p = groups.setdefault(row[1], {'Aerial': [], 'Ground': []})
        if len(p[row[3]]) < 2:
            p[row[3]].append(i)
    ids = [p for p in groups.values() if len(p['Aerial']) == len(p['Ground']) == 2][:2]
    return loader.fast_batch_collator([dataset[i] for p in ids for v in p.values() for i in v])


def fresh_batch(batch):
    return dict(batch, images=batch['images'].clone())


@torch.no_grad()
def embeddings(model, batch):
    model.eval()
    return model(fresh_batch(batch)).detach()


def smoke_backward(model, batch, target_name):
    model.train()
    losses = model(fresh_batch(batch))
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    grad = dict(model.named_parameters())[target_name].grad
    assert grad is not None and torch.isfinite(grad).all() and grad.ne(0).any(), target_name
    model.zero_grad(set_to_none=True)
    return dict(loss=float(total.detach()), gradient_norm=float(grad.norm()))


def check_selectors():
    for mode in ('random', 'ties', 'cluster', 'deficit'):
        scores = torch.randn(3, 210)
        valid = torch.ones_like(scores, dtype=torch.bool)
        if mode == 'ties':
            scores.zero_()
        if mode in ('cluster', 'deficit'):
            scores[:, :50] += 100
        if mode == 'deficit':
            valid[:, 48:50] = False
        got = spatial_top64(scores, valid)
        for b, vector in enumerate(scores.tolist()):
            order = sorted((i for i, value in enumerate(valid[b]) if value), key=lambda i: (-vector[i], i))
            selected = set(order[:48])
            for left, right in ((0, 50), (50, 100), (100, 150), (150, 210)):
                selected.update([i for i in order if left <= i < right and i not in selected][:4])
            selected.update([i for i in order if i not in selected][:64-len(selected)])
            assert got[b].tolist() == [i for i in order if i in selected]
    return ['random', 'ties', 'cluster', 'deficit']


def check_balance():
    logits = torch.zeros((3, 4), requires_grad=True)
    probability = F.softmax(logits, dim=-1)
    ranks = torch.tensor([[0, 1], [0, 1], [0, 2]])
    loss, counts, _ = actual_balance(probability, ranks)
    assert counts.tolist() == [3, 2, 1, 0] and loss.item() == 1
    loss.backward()
    assert logits.grad.ne(0).any() and torch.isfinite(logits.grad).all()
    empty, _, _ = actual_balance(probability[:0], ranks[:0])
    assert empty == 0
    balanced, _, _ = actual_balance(probability[:2], torch.tensor([[0, 1], [2, 3]]))
    assert balanced == 1


def check_resume():
    with tempfile.TemporaryDirectory() as folder:
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        scaler = torch.amp.GradScaler('cpu', init_scale=128)
        scaler.scale(model(torch.ones(1, 2)).sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        checkpointer = Checkpointer(model, folder, optimizer=optimizer, lr_sched=scheduler, grad_scaler=scaler,
                                    random_state=RandomState())
        identity = dict(variant='E5', config_hash='test')
        expected = model.weight.detach().clone()
        checkpointer.save('E005', epoch=4, global_step=5*STEPS, run_identity=identity, sampler_seed=8)
        with torch.no_grad():
            model.weight.zero_()
        scheduler.step()
        sampler = SimpleNamespace()
        class IterableLoader:
            batch_sampler = SimpleNamespace(sampler=sampler)

            def __iter__(self):
                return iter(())

        trainer = SimpleNamespace(checkpointer=checkpointer, identity=identity, data_loader=IterableLoader(),
                                  _trainer=SimpleNamespace(), cfg=SimpleNamespace(SOLVER=SimpleNamespace(IMS_PER_BATCH=256)),
                                  console=SimpleNamespace(phase=lambda text: None))
        PilotTrainer.resume(trainer, Path(folder) / 'E005.pth')
        assert trainer.start_epoch == 5 and sampler.consumed == 5*STEPS*256 and scheduler.last_epoch == 1
        torch.testing.assert_close(model.weight, expected)


def test():
    torch.set_num_threads(4)
    manifest = read_frozen_split(SHARED / 'split_manifest.json', BASE / 'split_manifest.json')
    cfg = config(SHARED)
    cfg.defrost()
    cfg.MODEL.DEVICE = 'cpu'
    cfg.MODEL.HEADS.NUM_CLASSES = 2250
    cfg.freeze()
    base_smoke = json.loads((BASE / 'E4_token_mask/smoke/smoke.json').read_text(encoding='utf-8'))
    seed_all_rng(0)
    batch = train_batch(cfg, manifest)
    variants = {}
    for variant in RUNS:
        print(f'Checking {variant} on CPU', flush=True)
        seed_all_rng(0)
        model = build_model(cfg)
        base_hash = fingerprint(model)
        assert base_hash == base_smoke['shared_initial_state_sha256'], (base_hash, 'E4 initial state differs')
        before_params = sum(p.numel() for p in model.parameters())
        baseline = embeddings(model, batch)
        info = dict(pristine_sha256=base_hash, baseline_parameters=before_params)
        if variant == 'E5':
            groups = (model.backbone.share_experts, model.backbone.sky_experts, model.backbone.ground_experts)
            experts = [group[0] for group in groups]
            old = [expert.prm.cross_attn for expert in experts]
            z = torch.randn(3, 1, 768)
            q = torch.randn(3, 16, 768)
            ref = [attention(q, z, z).detach() for attention in old]
            shared = fingerprint(model, ('.prm.cross_attn.',))
            rng = torch.get_rng_state()
            apply_experiment(model, variant)
            assert torch.equal(torch.get_rng_state(), rng)
            assert fingerprint(model, ('.prm.cross_attn.',)) == shared
            with torch.no_grad():
                info['experts_fp32'] = [compare(expert.prm.cross_attn(q, z, z), value)
                                        for expert, value in zip(experts, ref)]
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    info['experts_cpu_amp_bfloat16'] = [error(expert.prm.cross_attn(q, z, z), attention(q, z, z))
                                                       for expert, attention in zip(experts, old)]
            old[0](q, z, z).sum().backward()
            assert not old[0].q_proj.weight.grad.any() and not old[0].k_proj.weight.grad.any()
            actual = embeddings(model, batch)
            info['embedding_fp32'] = compare(actual, baseline)
            info['distance_fp32'] = compare(F.normalize(actual) @ F.normalize(actual).T,
                                            F.normalize(baseline) @ F.normalize(baseline).T)
            model.train()
            sum(model(fresh_batch(batch)).values()).backward()
            grads = [expert.prm.cross_attn.projection.weight.grad for group in groups for expert in group
                     if expert.prm.cross_attn.projection.weight.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.ne(0).any() for g in grads)
            info['fused_projections_with_gradient'] = len(grads)
        elif variant == 'E6':
            info['selector_cases'] = check_selectors()
            apply_experiment(model, variant)
            selected = embeddings(model, batch)
            assert selected.shape == baseline.shape and torch.isfinite(selected).all()
            model.backbone.pilot_balanced_patches = False
            info['bypass'] = compare(embeddings(model, batch), baseline)
            model.backbone.pilot_balanced_patches = True
            info['backward'] = smoke_backward(model, batch, 'backbone.share_gcn.gcn_weights')
        else:
            check_balance()
            model.train()
            rng = RandomState()
            snapshot = rng.state_dict()
            layers = router_groups(model.backbone)
            routing = []
            handles = [r.register_forward_hook(lambda m, i, out: routing.append(tuple(t.detach() for t in out[:2])))
                       for r in layers.values()]
            with torch.no_grad():
                first = model(fresh_batch(batch))
                apply_experiment(model, variant)
                rng.load_state_dict(snapshot)
                second = model(fresh_batch(batch))
            n = len(routing)//2
            for a, b in zip(routing[:n], routing[n:]):
                for x, y in zip(a, b):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            for name in first.keys() - {'load_balance_loss'}:
                compare(first[name], second[name])
            for handle in handles:
                handle.remove()
            info['routing_tensors_identical'] = n
            info['balance_old'] = float(first['load_balance_loss'])
            info['balance_new'] = float(second['load_balance_loss'])
            result = embeddings(model, batch)
            assert result.shape == baseline.shape
            for router in layers.values():
                router.pilot_actual_load = False
            info['embedding_inference'] = compare(embeddings(model, batch), result)
            for router in layers.values():
                router.pilot_actual_load = True
            info['backward'] = smoke_backward(model, batch, 'backbone.share_router.gate.weight')
        info['parameters'] = sum(p.numel() for p in model.parameters())
        info['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        info['removed_parameters'] = before_params - info['parameters']
        assert info['removed_parameters'] == (21261312 if variant == 'E5' else 0)
        target = BASE / RUNS[variant] / 'preflight'
        target.mkdir(parents=True, exist_ok=True)
        write_json(target / 'cpu.json', info)
        if variant == 'E5':
            write_json(target / 'equivalence_report.json', info)
        variants[variant] = info
        del model
        gc.collect()
    check_resume()
    print('PASS E5/E6/E7 identity, numeric checks, small-batch backward and checkpoint restore', flush=True)


if __name__ == '__main__':
    with EventStorage():
        test()
