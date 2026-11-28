"""Exercise selector, actual shared model, and the existing resume path."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fastreid.modeling import build_model
from fastreid.utils.env import RandomState, seed_all_rng
from fastreid.utils.events import EventStorage
from pilot_srcps import grid_positions, kernel, ordered_indices, original_top64, select_patches
from run_pilot import (BASE, SHARED, STEPS, Checkpointer, PilotTrainer, apply_experiment, config,
                       make_identity, read_frozen_split, save_setup, training_dataset, write_json)
from fastreid.data.build import fast_batch_collator


def oracle(raw, feat, grid, lam, beta, inv=None):
    original = original_top64(raw)
    if not (lam or beta) or (raw.max() - raw.min()) <= 1e-8:
        return original.squeeze(0).tolist()
    scores = raw[0].tolist()
    native = set(original[0].tolist())
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i not in native, i))[:96]
    picked = order[:48]
    candidates = order[48:]
    normalized = F.normalize(feat[0].float(), dim=-1, eps=1e-12)
    cosine = (normalized @ normalized.T).clamp(0, 1)
    distances = (grid[:, None] - grid[None, :]).square().sum(-1)
    values = cosine * (-distances / 2).exp()
    relevance = (raw[0] - raw.min()) / (raw.max() - raw.min())
    for _ in range(16):
        scores_now = relevance[candidates] - lam * values[candidates][:, picked].amax(1)
        scores_now -= beta * torch.tensor([inv is not None and i in inv for i in candidates])
        best = candidates[int(scores_now.argmax())]
        picked.append(best)
        candidates.remove(best)
    return [i for i in order if i in picked]


def unit_test():
    generator = torch.Generator().manual_seed(11)
    for height, width in ((8, 8), (9, 8), (12, 8), (21, 10)):
        n = height * width
        inv = torch.rand(4, n, generator=generator)
        spe = torch.rand(4, n, generator=generator)
        inv[1, :60] = 2
        spe[1, :] = 4
        spe[2, :100] = .501
        inv[3].fill_(1e-9)
        inv[3, 0] = 0
        feat = torch.randn(4, n, 12, generator=generator)
        feat[2, :18] = 0
        coords = grid_positions(height, width, feat.device)
        for lam, beta in ((.10, .03), (0, .03), (.10, 0), (0, 0)):
            selected_inv, selected_spe, reasons = select_patches(inv, spe, feat, height, width, lam, beta)
            for i in range(len(feat)):
                exp_inv = oracle(inv[i:i+1], feat[i:i+1], coords, lam, 0)
                exp_spe = oracle(spe[i:i+1], feat[i:i+1], coords, lam, beta, set(exp_inv))
                assert selected_inv[i].tolist() == exp_inv
                assert selected_spe[i].tolist() == exp_spe
                for actual, raw, reason in ((exp_inv, inv[i:i+1], reasons[i, 0]),
                                            (exp_spe, spe[i:i+1], reasons[i, 1])):
                    assert len(set(actual)) == 64 and min(actual) >= 0 and max(actual) < n
                    if not reason:
                        ranked = ordered_indices(raw, original_top64(raw))[0]
                        assert set(ranked[:48].tolist()) <= set(actual) <= set(ranked[:96].tolist())
        feat[0] = float('nan')
        a, b, flags = select_patches(inv, spe, feat, height, width)
        assert flags[0].tolist() == [2, 2]
        assert torch.equal(a[0], original_top64(inv)[0]) and torch.equal(b[0], original_top64(spe)[0])

    row = torch.arange(120, 0, -1).float()[None]
    row[0, :50] *= 30
    dense = torch.zeros(1, 120, 2)
    a, b, _ = select_patches(row, row, dense, 12, 10, 0, .03)
    assert torch.equal(a, original_top64(row))
    assert torch.equal(a[:, :48], b[:, :48]) and 48 in b[0]
    # Once the candidate relevance gaps get small, exact-index overlap does affect the tail.
    assert not torch.equal(a, b)
    coords = grid_positions(12, 10, dense.device)
    assert torch.equal((coords[[1, 10, 11]] - coords[0]).square().sum(-1), torch.tensor([1., 1., 2.]))
    f = torch.tensor([[[1., 0.], [1., 0.], [1., 0.], [-1., 0.]]])
    pos = coords[[0, 1, 10, 11]][None]
    k = kernel(f, pos, f, pos)[0]
    assert k[0, 1] > 0 and k[0, 3] == 0
    assert torch.equal(torch.maximum(k[:, :2].amax(1), k[:, 2]), k[:, :3].amax(1))
    adjacent, distant = kernel(f[:, :1], coords[[0]][None], f[:, 1:3], coords[[1, 9]][None]).flatten()
    assert adjacent > distant
    for bad, height, width in ((row[:, :63], 7, 9), (row.nan_to_num(), 12, 9),
                               (row.masked_fill(row == row.max(), float('inf')), 12, 10)):
        try:
            select_patches(bad, bad, dense[:, :bad.size(1)], height, width)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError('Invalid original selector input accepted')
    return dict(status='passed', cases=['scalar oracle', 'N=64,72,96,210', 'ties', 'constant and near-constant',
                                      'zeros and NaN features', 'nonfinite raw rejected', 'kernel and grid',
                                      'quantified greedy updates', 'soft cross-overlap', 'native zero path'])


def check_resume(identity):
    with tempfile.TemporaryDirectory() as directory:
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, 1)
        scaler = torch.amp.GradScaler('cpu', init_scale=128, growth_interval=1)
        inputs = torch.ones(1, 2)
        scaler.scale(model(inputs).sum()).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        checkpointer = Checkpointer(model, directory, optimizer=opt, scheduler=sched, grad_scaler=scaler,
                                    random_state=RandomState())
        expected = model.weight.detach().clone()
        expected_rng = torch.get_rng_state().clone()
        expected_grad = next(iter(opt.state.values()))['momentum_buffer'].clone()
        checkpointer.save('E005', epoch=4, global_step=5*STEPS, run_identity=identity, sampler_seed=8)
        with torch.no_grad():
            model.weight.zero_()
        for values in opt.state.values():
            values['momentum_buffer'].zero_()
        torch.rand(5)
        sched.step()
        scaler.load_state_dict(dict(scaler.state_dict(), scale=1024.))
        sampler = SimpleNamespace()

        class TinyLoader:
            batch_sampler = SimpleNamespace(sampler=sampler)

            def __iter__(self):
                return iter(())

        trainer = SimpleNamespace(checkpointer=checkpointer, identity=identity, data_loader=TinyLoader(),
                                  _trainer=SimpleNamespace(), cfg=SimpleNamespace(SOLVER=SimpleNamespace(IMS_PER_BATCH=256)),
                                  console=SimpleNamespace(phase=lambda _: None))
        PilotTrainer.resume(trainer, Path(directory)/'E005.pth')
        assert trainer.start_epoch == 5 and sched.last_epoch == 1 and sampler.consumed == 5*STEPS*256
        assert scaler.get_scale() == 256 and sampler._seed == 8
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert torch.equal(next(iter(opt.state.values()))['momentum_buffer'], expected_grad)
        torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)


def cpu_model_cfg(target):
    cfg = config(target, 'E6').clone()
    cfg.defrost()
    cfg.MODEL.DEVICE, cfg.MODEL.HEADS.NUM_CLASSES = 'cpu', 2250
    cfg.freeze()
    return cfg


def test_model(cfg, manifest):
    seed_all_rng(0)
    ds = training_dataset(cfg, manifest)
    people = {}
    for i, (_, pid, _, view) in enumerate(manifest['train']):
        rows = people.setdefault(pid, {'Aerial': [], 'Ground': []})[view]
        if len(rows) < 2:
            rows.append(i)
    people = [r for r in people.values() if all(len(indices) == 2 for indices in r.values())][:2]
    batch = fast_batch_collator([ds[i] for r in people for rows in r.values() for i in rows])
    seed_all_rng(0)
    model = build_model(cfg)
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    fingerprint = digest.hexdigest()
    initial = json.loads((BASE/'E4_token_mask/smoke/smoke.json').read_text(encoding='utf-8'))
    assert fingerprint == initial['shared_initial_state_sha256']
    model.eval()
    signature = {name: (p.shape, p.requires_grad) for name, p in model.named_parameters()}
    state_keys = tuple(model.state_dict())
    rng = torch.get_rng_state().clone()
    observed = []

    def observe(inv, spe, features, _, result):
        a, b, flags = result
        assert not a.requires_grad and not b.requires_grad and flags.shape == (len(features), 2)
        if model.backbone.pilot_srcps_penalties == (0, 0):
            for raw, selected in ((inv, a), (spe, b)):
                expected = original_top64(raw)
                assert torch.equal(expected, selected)
                gather = lambda idx: features.gather(1, idx[:, :, None].expand(-1, -1, features.size(-1)))
                assert torch.equal(gather(expected), gather(selected))
        observed.append((a, b))

    graph_inputs = []
    hook = model.backbone.share_gcn.register_forward_pre_hook(
        lambda _, args: graph_inputs.append(args[0].detach().clone()))
    with torch.no_grad():
        original = model(dict(batch, images=batch['images'].clone()))
        model.backbone.pilot_selector_observer = observe
        model.backbone.pilot_srcps_penalties = (0, 0)
        apply_experiment(model)
        zero = model(dict(batch, images=batch['images'].clone()))
        for past, current in zip(graph_inputs[:2], graph_inputs[2:], strict=True):
            assert torch.equal(past, current)
        hook.remove()
        assert torch.equal(original, zero) and original.shape == (len(batch['images']), 1536)
        model.backbone.pilot_srcps_penalties = (.1, .03)
        result = model(dict(batch, images=batch['images'].clone()))
        assert result.shape == original.shape and result.isfinite().all()
        assert torch.equal(rng, torch.get_rng_state())
    assert signature == {name: (p.shape, p.requires_grad) for name, p in model.named_parameters()}
    assert state_keys == tuple(model.state_dict())

    model.train()
    # Keep the real forward and check that no branch creates or removes gradient routes.
    gradients = []
    for enabled in (False, True):
        model.zero_grad(set_to_none=True)
        apply_experiment(model, enabled)
        if not enabled:
            del model.backbone.pilot_selector_observer
        with EventStorage(0):
            loss = sum(model(dict(batch, images=batch['images'].clone())).values())
        loss.backward()
        gradient_names = {name for name, p in model.named_parameters() if p.grad is not None}
        assert math.isfinite(float(loss.detach())) and model.backbone.share_gcn.gcn_weights.grad.isfinite().all()
        gradients.append(gradient_names)
    assert gradients[0] == gradients[1]
    features = torch.randn(2, 80, 7, requires_grad=True)
    score = torch.rand(2, 80, requires_grad=True)
    idx, _, _ = select_patches(score, score, features, 10, 8)
    features.gather(1, idx[:, :, None].expand(-1, -1, 7)).sum().backward()
    assert features.grad.ne(0).sum() == 2*64*7 and score.grad is None
    replay = []

    def checkpointed(values):
        indices, _, _ = select_patches(score, score, values, 10, 8)
        replay.append(indices.clone())
        return values.gather(1, indices[:, :, None].expand(-1, -1, 7)).square()

    checkpoint(checkpointed, features, use_reentrant=False).sum().backward()
    assert len(replay) == 2 and torch.equal(replay[0], replay[1])
    return dict(status='passed', embedding_dimension=1536, zero_penalty_embedding_exact=True,
                zero_penalty_indices_gather_gcn_exact=True, state_dict_signature_equal=True,
                gradient_route_equal=True, gather_gradient=True, parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), added_parameters=0,
                rng_unchanged_during_eval=True, synthetic_checkpoint_recomputation_exact=True,
                shared_initial_state_sha256=fingerprint, parser_or_depth_input=False)


def main():
    torch.set_num_threads(4)
    target = BASE/'E6_srcps'
    manifest = read_frozen_split(SHARED/'split_manifest.json', BASE/'split_manifest.json')
    cfg = config(target, 'E6')
    identity = make_identity(cfg, 'E6', manifest)
    save_setup(cfg, manifest, target, identity)
    print('Checking SRCPS CPU selector', flush=True)
    write_json(target/'preflight/unit_tests.json', dict(unit_test(), identity=identity))
    check_resume(identity)
    print('Checking real CARGO model forward/backward', flush=True)
    result = test_model(cpu_model_cfg(target), manifest)
    write_json(target/'preflight/regression.json', dict(result, identity=identity, resume_roundtrip=True))
    print('PASS SRCPS CPU selector, model regression and checkpoint roundtrip', flush=True)


if __name__ == '__main__':
    main()
