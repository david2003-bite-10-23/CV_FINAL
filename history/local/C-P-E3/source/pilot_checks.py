"""Preflight checks that avoid launching an additional training experiment."""

import ast
from itertools import islice
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from fastreid.data.transforms import build_transforms
from fastreid.modeling.backbones.vision_transformer_multiview_ViSA import Attention
from fastreid.utils.env import RandomState
from fastreid.utils.checkpoint import Checkpointer
from pilot_data import ResumableIdentitySampler
from pilot_eval import aqe, score
from pilot_variants import build_depth_guide, local_pairs, mask_probability, semantic_mask
from run_pilot import BASE, GeneratorState, PilotTrainer, config, training_dataset


def check_resume(sampler):
    with tempfile.TemporaryDirectory() as directory:
        rng = torch.Generator().manual_seed(42)
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        lr = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        scaler = torch.amp.GradScaler('cpu', init_scale=128)
        loss = model(torch.ones(1, 2)).sum()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        lr.step()
        checkpointer = Checkpointer(model, directory, optimizer=optimizer, lr_sched=lr, grad_scaler=scaler,
                                   random_state=RandomState(), mask_generator=GeneratorState(rng))
        trainer = SimpleNamespace(
            checkpointer=checkpointer, cfg=SimpleNamespace(SOLVER=SimpleNamespace(IMS_PER_BATCH=256)),
            identity={'variant': 'E4'}, iters_per_epoch=181,
            _trainer=SimpleNamespace(), console=SimpleNamespace(phase=lambda _: None))
        loader = torch.utils.data.DataLoader(range(1), sampler=sampler, batch_size=256)
        trainer.data_loader = loader
        checkpointer.save('E005', epoch=4, global_step=905, run_identity=trainer.identity, sampler_seed=8)
        expected_weight = model.weight.detach().clone()
        expected_mask = torch.rand(4, generator=rng)
        with torch.no_grad():
            model.weight.zero_()
        lr.step()
        PilotTrainer.resume(trainer, Path(directory) / 'E005.pth')
        assert trainer.start_epoch == 5 and sampler.consumed == 905 * 256 and lr.last_epoch == 1
        torch.testing.assert_close(model.weight, expected_weight)
        torch.testing.assert_close(torch.rand(4, generator=rng), expected_mask)


def checks():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    manifest = json.loads((BASE / 'split_manifest.json').read_text(encoding='utf-8'))
    cfg = config(BASE, 'E3')
    depth_set = training_dataset(cfg, manifest)
    from pilot_data import read_image
    old = RandomState()
    state = old.state_dict()
    path = depth_set.img_items[0][0]
    expected = build_transforms(cfg)(read_image(path))
    expected_rng = torch.get_rng_state()
    old.load_state_dict(state)
    item = depth_set[0]
    torch.testing.assert_close(item['images'], expected, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    depth_set.close()

    s0 = ResumableIdentitySampler(depth_set.img_items, 256, 4, seed=8)
    stream = iter(s0)
    list(islice(stream, 512))
    after_512 = np.random.get_state()
    expected = list(islice(stream, 1024))
    s1 = ResumableIdentitySampler(depth_set.img_items, 256, 4, seed=8)
    s1.consumed = 512
    np.random.set_state(after_512)
    assert list(islice(s1, 1024)) == expected
    check_resume(s1)

    rng = torch.Generator().manual_seed(0)
    mask = semantic_mask(16, 16, 1., rng)
    assert mask[:, :1].sum() == 0
    assert mask[:, 1:17].sum(1).eq(2).all() and mask[:, 17:].sum(1).eq(2).all()
    assert [mask_probability(n) for n in (1, 3, 4, 5, 6, 20)] == [0, 0, 1/6, 1/3, .5, .5]
    attention = Attention(24, 12).eval()
    probabilities = []
    handle = attention.attn_drop.register_forward_hook(lambda _m, _i, value: probabilities.append(value))
    tokens = torch.randn(2, 33, 24)
    torch.testing.assert_close(attention(tokens), attention(tokens, key_padding_mask=torch.zeros_like(mask[:2])))
    attention(tokens, key_padding_mask=mask[:2])
    assert not probabilities[-1].masked_select(mask[:2, None, None]).any()
    torch.testing.assert_close(probabilities[-1].sum(-1), torch.ones_like(probabilities[-1].sum(-1)))

    d = torch.rand(2, 2, 256, 128)
    d[:, 1] = 1
    d[:, 1, :12] = 0
    delta, valid = build_depth_guide(d)
    assert valid.shape == (2, 210) and not valid[:, :10].any() and valid[:, 10:].all()
    assert not delta[:, ~local_pairs(torch.device('cpu'))].any() and not delta[:, :10].any()
    tokens = torch.randn(2, 212, 24)
    baseline = attention(tokens)
    base_probs = probabilities[-1]
    torch.testing.assert_close(attention(tokens, depth_guide=(delta, torch.zeros(2))), baseline)
    attention(tokens, depth_guide=(delta, torch.full((2,), .05)))
    torch.testing.assert_close(base_probs[:, 4:], probabilities[-1][:, 4:])
    # CLS and View query rows remain exactly the same; their key logits are unchanged,
    # even though their probabilities can change through the patch-row normalizer.
    torch.testing.assert_close(base_probs[:, :, :2], probabilities[-1][:, :, :2])
    handle.remove()

    reference = {'np': np}
    script = ast.parse((Path(__file__).parent / 'tools' / 'posthoc_val.py').read_text(encoding='utf-8'))
    functions = [node for node in script.body if isinstance(node, ast.FunctionDef) and node.name in ('l2n', 'aqe')]
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<upstream posthoc>', 'exec'), reference)
    features = F.normalize(torch.randn(40, 32), dim=1).numpy()
    np.testing.assert_array_equal(aqe(features, 8), reference['aqe'](features, 8))
    pids = np.arange(40) % 8
    cameras = np.arange(40) // 8
    for method in ('plain', 'aqe', 'reranking'):
        result = score(features, pids, cameras, 8, method)
        assert result['valid_queries'] == 8 and 0 <= result['rank1_pct'] <= 100

    reference_queries = json.loads((Path(__file__).parent / 'results' / 'val' /
                                    'per_query_personvit_experts4.json').read_text(encoding='utf-8'))
    for upstream_name, rows in reference_queries.items():
        protocol = upstream_name.removeprefix('CARGO_VAL').lstrip('_') or 'ALL'
        known = {Path(row['path']).name for row in rows}
        ours = {Path(row[0]).name for row in manifest['protocols'][protocol]['query']}
        assert known <= ours, (protocol, len(known - ours))
        print(f'{protocol} upstream valid query filenames matched: {len(known)}')
    print('PASS paired RGB/RNG, sampler replay, depth geometry, mask visibility, AQE parity, and rank backends')


if __name__ == '__main__':
    checks()
