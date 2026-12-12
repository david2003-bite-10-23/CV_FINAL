"""Train-only and synthetic preflight for the revised E6/E7 code."""

import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import zlib

from PIL import Image
import numpy as np
import torch
import torchvision.transforms as T

from fastreid.data import build as loader
from fastreid.data.transforms import build_transforms
from fastreid.data.transforms.transforms import ToTensor
from fastreid.modeling import build_model
from fastreid.utils.checkpoint import Checkpointer
from fastreid.utils.env import RandomState, seed_all_rng
from fastreid.utils.events import EventStorage
from pilot_data import read_frozen_split, sha, write_json
from pilot_experiments import actual_balance, apply_experiment, part_stats, part_top64, router_groups
from pilot_parts import ParserBlocked, ParsingDataset, open_cache, paired_parts
from run_pilot import BASE, CARGO, PROJECT, RUNS, SHARED, STEPS, PilotTrainer, config, training_dataset


def fingerprint(model, excluded=()):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if any(name.startswith(part) for part in excluded):
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def real_train_batch(cfg, manifest):
    dataset = training_dataset(cfg, manifest)
    people = {}
    for i, (_, person, _, view) in enumerate(manifest['train']):
        choices = people.setdefault(person, {'Aerial': [], 'Ground': []})[view]
        if len(choices) < 2:
            choices.append(i)
    selected = [person for person in people.values() if all(len(items) == 2 for items in person.values())][:2]
    return loader.fast_batch_collator([dataset[i] for person in selected for items in person.values() for i in items])


def check_selector():
    scores = torch.randn(5,210)
    scores[2].zero_()  # all ties
    scores[4] = torch.linspace(1,-1,210)
    p = torch.zeros((5,210,8))
    p[:,:,0] = 1
    p[0,50:130,0] = 0
    p[0,50:130,1] = .55
    p[0,50:130,2] = .45
    p[4,100:102,0] = 0
    p[4,100:102,5] = 1
    invalid = torch.tensor([True,True,False,True,True])
    indices, fallback, reference = part_top64(scores, p, invalid)
    assert all(len(set(row)) == 64 for row in indices.tolist())
    for i in (0,4):
        assert set(scores[i].topk(48).indices.tolist()) <= set(indices[i].tolist())
    assert torch.equal(indices[1:4], reference[1:4])
    assert fallback[4].item() == 14 and {100,101} <= set(indices[4].tolist())
    _, other, _ = part_top64(-scores, p, invalid)
    assert torch.equal(part_top64(scores,p,invalid)[0], indices)
    assert torch.isfinite(part_stats(p, indices, fallback, reference, torch.tensor([1,6,7,13,3]), invalid)).all()
    malformed = p.clone()
    malformed[0,0,0] = torch.nan
    try:
        part_top64(scores, malformed, invalid)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Expected non-finite parser data rejection')
    return dict(output_shape=list(indices.shape), fallbacks=fallback.tolist(), reverse_fallbacks=other.tolist())


def check_alignment(cfg, manifest):
    pixels = np.zeros((256,128,3), dtype=np.uint8)
    pixels[:, :64, 0] = 255
    image = Image.fromarray(pixels)
    p = torch.zeros(8,256,128)
    p[1,:,:64] = 1
    p[0,:,64:] = 1
    color, patches = paired_parts(image, p.clone(), T.Compose([T.RandomHorizontalFlip(p=1), ToTensor()]))
    pooled_red = torch.nn.functional.avg_pool2d(color[0][None,None] / 255, 16, stride=12).flatten()
    torch.testing.assert_close(patches[:,1], pooled_red, atol=0, rtol=0)
    torch.testing.assert_close(patches.sum(1), torch.ones(210), atol=0, rtol=0)
    transforms = build_transforms(cfg, is_train=True)
    for seed in range(6):
        torch.manual_seed(seed)
        expected = transforms(image)
        state = torch.get_rng_state()
        torch.manual_seed(seed)
        actual, parts = paired_parts(image, p.clone(), transforms)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(parts.sum(1), torch.ones(210))
        assert torch.equal(state, torch.get_rng_state())
    source = CARGO / manifest['train'][0][0]
    from fastreid.data.data_utils import read_image
    width, height = read_image(str(source)).size
    entry = np.zeros((8,height,width), dtype='<f2')
    entry[1] = 1
    with tempfile.TemporaryDirectory() as folder:
        database = Path(folder) / 'fixture.sqlite'
        with sqlite3.connect(database) as db:
            db.execute('CREATE TABLE parts (path, image_sha, height, width, payload, valid)')
            db.execute('INSERT INTO parts VALUES (?,?,?,?,?,?)',
                       (manifest['train'][0][0], sha(source), height,width,zlib.compress(entry.tobytes()),1))
        db.close()
        row = manifest['train'][0]
        dataset = ParsingDataset([(str(source),row[1],row[2],row[3])], build_transforms(cfg, False), database, False)
        item = dataset[0]
        assert item['part_probs'].shape == (210,8) and item['part_probs'][:,1].eq(1).all()
        dataset.close()
        try:
            open_cache(Path(folder), PROJECT, manifest)
        except ParserBlocked:
            pass
        else:
            raise AssertionError('Missing parser cache cannot authorize training')
    return dict(flip_patch_alignment=True, padding_crop_erasing_rng_equal=True, sqlite_identity_checked=True)


def check_balance():
    logits = torch.tensor([[.27,.26,.24,.23]]).log().repeat(3,1).requires_grad_()
    idx = torch.tensor([[0,1]] * 3)
    loss, counts, p = actual_balance(logits.softmax(-1), idx)
    torch.testing.assert_close(loss, torch.tensor(1.06))
    assert counts.tolist() == [3,3,0,0] and not counts.requires_grad and p.requires_grad
    loss.backward()
    assert logits.grad.ne(0).any() and torch.isfinite(logits.grad).all()
    empty, _, _ = actual_balance(logits.softmax(-1)[:0], idx[:0])
    assert empty.item() == 0
    mixed, _, _ = actual_balance(torch.full((2,4),.25), torch.tensor([[0,1],[2,3]]))
    assert mixed.item() == 1


def check_resume():
    with tempfile.TemporaryDirectory() as directory:
        model = torch.nn.Linear(2,2)
        opt = torch.optim.SGD(model.parameters(), lr=.1, momentum=.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, 1)
        scaler = torch.amp.GradScaler('cpu', init_scale=128)
        scaler.scale(model(torch.ones(1,2)).sum()).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        checkpointer = Checkpointer(model, directory, optimizer=opt, lr_sched=sched, grad_scaler=scaler,
                                    random_state=RandomState())
        identity = dict(variant='E7', revision='human_parts_mlp_switch_v2')
        expected = model.weight.detach().clone()
        checkpointer.save('E005', epoch=4, global_step=5*STEPS, run_identity=identity, sampler_seed=8)
        with torch.no_grad():
            model.weight.zero_()
        sched.step()
        sampler = SimpleNamespace()
        class TinyLoader:
            batch_sampler = SimpleNamespace(sampler=sampler)
            def __iter__(self):
                return iter(())
        trainer = SimpleNamespace(checkpointer=checkpointer, identity=identity, data_loader=TinyLoader(),
                                  _trainer=SimpleNamespace(), cfg=SimpleNamespace(SOLVER=SimpleNamespace(IMS_PER_BATCH=256)),
                                  console=SimpleNamespace(phase=lambda text: None))
        PilotTrainer.resume(trainer, Path(directory)/'E005.pth')
        assert trainer.start_epoch == 5 and sched.last_epoch == 1 and sampler.consumed == 5*STEPS*256
        torch.testing.assert_close(model.weight, expected)


def main():
    torch.set_num_threads(4)
    manifest = read_frozen_split(SHARED/'split_manifest.json', BASE/'split_manifest.json')
    cfg = config(SHARED)
    cfg.defrost()
    cfg.MODEL.DEVICE, cfg.MODEL.HEADS.NUM_CLASSES = 'cpu', 2250
    cfg.freeze()
    E4 = json.loads((BASE/'E4_token_mask/smoke/smoke.json').read_text(encoding='utf-8'))
    seed_all_rng(0)
    batch = real_train_batch(cfg, manifest)
    for variant, folder in RUNS.items():
        print(f'Checking revised {variant}', flush=True)
        seed_all_rng(0)
        model = build_model(cfg)
        pristine = fingerprint(model)
        assert pristine == E4['shared_initial_state_sha256']
        before = sum(p.numel() for p in model.parameters())
        info = dict(pristine_sha256=pristine, original_parameters=before)
        if variant == 'E6':
            info['synthetic_selector'] = check_selector()
            info['alignment'] = check_alignment(cfg, manifest)
            model.eval()
            with torch.no_grad():
                orig = model(dict(batch,images=batch['images'].clone()))
                apply_experiment(model, variant)
                p = torch.zeros(len(batch['images']),210,8)
                p[:,:,0] = 1
                augmented = dict(batch, part_probs=p, parser_valid=torch.zeros(len(p),dtype=torch.long),
                                 part_camera=torch.ones(len(p),dtype=torch.long))
                fallback = model(dict(augmented,images=batch['images'].clone()))
                torch.testing.assert_close(fallback,orig,rtol=0,atol=0)
                info['full_fallback_equal'] = True
            p[:,:,0] = 0
            p[:,:,1] = .7
            p[:,:,2] = .3
            augmented['parser_valid'].fill_(1)
            model.train()
            loss = sum(model(dict(augmented,images=batch['images'].clone())).values())
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(model.backbone.share_gcn.gcn_weights.grad).all()
            info['backward_with_synthetic_parts'] = float(loss.detach())
        else:
            check_balance()
            exclusions = ('backbone.share_router.gate.', 'backbone.sky_router.gate.', 'backbone.ground_router.gate.')
            common = fingerprint(model, exclusions)
            rng = torch.get_rng_state()
            apply_experiment(model, variant)
            assert torch.equal(rng, torch.get_rng_state()) and common == fingerprint(model, exclusions)
            routers = router_groups(model.backbone)
            model.train()
            loss = sum(model(dict(batch,images=batch['images'].clone())).values())
            loss.backward()
            named = {}
            for group, router in routers.items():
                assert router.gate[0].in_features == 768 and router.gate[0].out_features == 64 and router.gate[2].out_features == 4
                weights = (router.gate[0].weight.grad, router.gate[2].weight.grad)
                assert all(x is not None and torch.isfinite(x).all() and x.ne(0).any() for x in weights)
                named[group] = {name: dict(count=p.numel(), shape=list(p.shape)) for name,p in router.gate.named_parameters()}
            assert len({r.gate[0].weight.data_ptr() for r in routers.values()}) == 3
            assert torch.isfinite(loss)
            info.update(balance_fixed_example=1.06, router_parameters=named, backward_loss=float(loss.detach()))
        info['parameters'] = sum(p.numel() for p in model.parameters())
        info['trainable_parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        info['added_parameters'] = info['parameters']-before
        assert info['added_parameters'] == (139200 if variant == 'E7' else 0)
        path = BASE/folder/'preflight'
        path.mkdir(parents=True, exist_ok=True)
        write_json(path/'cpu.json', info)
        del model
        gc.collect()
    check_resume()
    print('PASS revised E6/E7 forward, gradients, shared initialization and checkpoint resume', flush=True)


if __name__ == '__main__':
    with EventStorage():
        main()
