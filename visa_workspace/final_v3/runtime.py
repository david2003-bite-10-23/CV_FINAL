"""Read-only v3 model construction and isolated train-only acceptance probes."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch
from uuid import uuid4

import torch

from fastreid.solver import build_optimizer
from fastreid.solver.build import build_lr_scheduler
from fastreid.utils.env import seed_all_rng
from ..datasets import train_manifest
from ..model import build, optimizer_evidence, resolved
from ..settings import Blocked, inputs, local_settings, research_lock
from ..spec import ROOT, V3_SPECS, digest, put, read, sha
from ..train import Trainer, device_writer, require_cuda, training_workers
from .model import Proposed, tensor_hash, verify_origins


def v3_resolved(spec, weight=None, device="cuda", workers=0, classes=0, output=None):
    prefix = spec["id"][0]
    from ..spec import SPECS

    donor_spec = dict(SPECS[f"{prefix}-F-PV8"], frozen=False)
    cfg = resolved(donor_spec, weight=weight, device=device, workers=workers, classes=classes, output=output)
    cfg.defrost()
    cfg.SOLVER.PRETRAINED_LR_FACTOR = spec["pretrained_lr_factor"]
    cfg.MODEL.LOSSES.TRI.NORM_FEAT = spec.get("triplet_norm_feat", False)
    if not spec["native_visa"]:
        cfg.MODEL.LOSSES.CE.VIEW_OREG = False
        cfg.MODEL.BACKBONE.INNER_SUB = not spec["afm"]
    cfg.freeze()
    if not (spec["activation_checkpointing"] and spec["amp"] and cfg.MODEL.BACKBONE.ACTIVATION_CHECKPOINTING
            and cfg.SOLVER.AMP.ENABLED and cfg.SOLVER.IMS_PER_BATCH == spec["batch"]
            and not cfg.DATASETS.TESTS and not cfg.DATASETS.COMBINEALL):
        raise Blocked("The v3 AC/AMP/physical-batch/train-only lock differs")
    return cfg


def locked_model(spec, weight, classes, device, workers):
    from ..spec import SPECS

    cfg = v3_resolved(spec, weight, device, workers, classes)
    donor_spec = dict(SPECS[f"{spec['id'][0]}-F-PV8"], frozen=False)
    seed_all_rng(spec["seed"])
    donor_cfg = cfg.clone()
    donor_cfg.defrost()
    donor_cfg.MODEL.DEVICE = "cpu"
    donor_cfg.freeze()
    donor = build(donor_spec, donor_cfg)
    model = donor if spec["native_visa"] else Proposed(donor, spec)
    del donor
    origins, encoder = verify_origins(model, weight, spec["frozen"])
    if spec["native_visa"] and spec["frozen"]:
        from types import MethodType
        from ..model import train_frozen

        def mode(self, enabled=True):
            train_frozen(self, enabled)
            self.backbone.base.pos_drop.eval()
            return self

        model.train = MethodType(mode, model)
    model.frozen_encoder = encoder if spec["frozen"] else []
    model.train().eval().train()
    if spec["frozen"] and any(layer.training for layer in (model.backbone.base.blocks,
            model.backbone.base.norm, model.backbone.b1, model.backbone.base.pos_drop)):
        raise Blocked("Frozen model has active encoder stochastic modules")
    return model.to(device), cfg, origins, encoder


def verify_optimizer(model, cfg, spec, origins):
    opt, wrapper = build_optimizer(cfg, model)
    groups = optimizer_evidence(cfg, model, opt, wrapper)
    params = dict(model.named_parameters())
    idx = {name: i for i, group in enumerate(groups) for name in group["names"]}
    optim_storage = {p.untyped_storage().data_ptr() for g in opt.param_groups for p in g["params"]}
    for name, item in origins.items():
        p = params[name]
        group = groups[idx[name]] if name in idx else None
        expected = (None if not p.requires_grad else .0016 if item["origin"].startswith("pretrained/")
                    or name in ("backbone.base.view_token_sky", "backbone.base.view_token_ground") else .008)
        if (group and group["lr"]) != expected or (p.requires_grad and p.untyped_storage().data_ptr() not in optim_storage):
            raise Blocked(f"Optimizer or contiguous storage mismatch for {name}")
        if not p.requires_grad and (p.grad is not None or p.untyped_storage().data_ptr() in optim_storage):
            raise Blocked(f"Fixed parameter overlaps optimizer storage: {name}")
        item.update(optimizer_group=idx.get(name), lr=expected, weight_decay=group["weight_decay"] if group else None,
                    storage_offset=p.storage_offset() if group else None)
    return opt, wrapper, groups


def prepare(key, local, folder, device):
    spec = V3_SPECS[key]
    root, weight, steps = inputs(spec, local)
    data = train_manifest(spec, root, steps)
    if steps != spec["steps_per_epoch"]:
        raise Blocked("Native steps do not match the v3 research lock")
    model, cfg, origins, encoder = locked_model(spec, weight, data["identities"], device,
                                                training_workers(spec, local))
    expected_grid = (21, 10 if spec["dataset"] == "CARGO" else 12)
    patch = model.backbone.base.patch_embed
    if (patch.num_y, patch.num_x) != expected_grid:
        raise Blocked("Converted positional grid does not match the dataset")
    opt, wrapper, groups = verify_optimizer(model, cfg, spec, origins)
    info = dict(spec_sha=digest(spec), train_manifest_sha=data["sha256"], steps=steps,
                converted_sha256=sha(weight), teacher_sha256=research_lock()["initialization"]["E240"]["sha256"],
                grid=expected_grid, encoder_sha=digest({name: origins[name]["sha256"] for name in encoder}),
                torch=str(torch.__version__), precision="AMP", ac=True, batch=spec["batch"])
    portable = cfg.clone()
    portable.defrost()
    portable.MODEL.BACKBONE.PRETRAIN_PATH = "@initialization/E240"
    (folder/"resolved.yaml").write_text(portable.dump(), encoding="utf-8")
    info["config_sha256"] = sha(folder/"resolved.yaml")
    if isinstance(model, Proposed):
        info["head_e0"] = {name: digest({k: tensor_hash(v) for k, v in head.state_dict().items()})
                          for name, head in (("H", model.heads), ("F", getattr(model, "f_head", None)))
                          if head is not None}
        info["afm_e0"] = {k: tensor_hash(v) for k, v in model.afm.state_dict().items()} if spec["afm"] else {}
    put(folder/"parameter_origin_manifest.json", origins)
    put(folder/"optimizer_groups.json", groups)
    put(folder/"frozen_parameters.json", {n: origins[n] for n in model.frozen_encoder})
    put(folder/"mode_audit.json", {"frozen": spec["frozen"], "b1_training": model.backbone.b1.training,
                                  "base_training": model.backbone.base.training,
                                  "pos_drop_training": model.backbone.base.pos_drop.training})
    return spec, root, data, model, cfg, opt, wrapper, info


def check_fixed(model, origins):
    for name in model.frozen_encoder:
        param = model.get_parameter(name)
        if param.grad is not None or tensor_hash(param) != origins[name]["sha256"]:
            raise Blocked(f"Frozen encoder mutated: {name}")


def afm_probe(model, batch, folder):
    from .afm import mask_stage

    if not isinstance(model, Proposed) or not model.spec["afm"]:
        return
    from fastreid.utils.events import EventStorage
    saved_buffers = {n: t.clone() for n, t in model.named_buffers()}
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    outputs, succeeding_inputs = [], []

    def record(g, v, module):
        if module is not model.afm:
            raise Blocked("AFM parameters are not shared across all blocks")
        result = mask_stage(g, v, module)
        outputs.append(result)
        return result

    def capture(_, args):
        succeeding_inputs.append(args[0].detach())

    blocks = [*model.backbone.base.blocks[:-1], model.backbone.b1]
    hooks = [block.register_forward_pre_hook(capture) for block in blocks[1:]]
    try:
        with patch("visa_workspace.final_v3.model.mask_stage", record), EventStorage():
            losses = model(dict(batch, images=batch["images"].clone()))
        if len(outputs) != 12 or len(succeeding_inputs) != 11:
            raise Blocked("AFM write-back coverage differs from S14")
        for output, tokens in zip(outputs[:-1], succeeding_inputs, strict=True):
            torch.testing.assert_close(output.detach(), tokens[:, 0], atol=0, rtol=0)
        norms = {}
        roles = ("H", "F") if hasattr(model, "f_head") else ("H",)
        for role in roles:
            names = ("earliest_afm_output", "shared_afm_weight", "aerial_view_token", "ground_view_token")
            grads = torch.autograd.grad(losses[f"{role}_ID"] + losses[f"{role}_Triplet"],
                (outputs[0], model.afm.last.weight, model.backbone.base.view_token_sky,
                 model.backbone.base.view_token_ground), retain_graph=role != roles[-1])
            norms[role] = {n: float(g.norm()) for n, g in zip(names, grads, strict=True)}
            if not all(bool(g.isfinite().all()) and float(g.norm()) > 0 for g in grads):
                raise Blocked(f"{role} ReID loss did not reach early AFM and both View Tokens")
    finally:
        for hook in hooks:
            hook.remove()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        for n, t in saved_buffers.items():
            model.get_buffer(n).copy_(t)
    put(folder/"afm_probe.json", dict(shared_applications=12, inter_block_g_writebacks=11,
                                    early_gradient_norms=norms, frozen=model.spec["frozen"]))


def ac_parity(model, raw, opt, folder):
    """Isolate an AC-off parity probe. Leave E0 weights, mode, BN and banks intact."""
    from fastreid.utils.events import EventStorage
    from .trainer import AlignmentState

    # Select up to eight images spanning domains and identities. The full
    # smoke uses the native loader independently.
    indices = list(dict.fromkeys([0, *[raw["viewids"].index(v) for v in sorted(set(raw["viewids"]))],
                                 *range(8)]))[:8]
    batch = {k: v[indices] if torch.is_tensor(v) and v.ndim else
             [v[i] for i in indices] if isinstance(v, (tuple, list)) and len(v) == len(raw["images"]) else v
             for k, v in raw.items()}
    afm_probe(model, batch, folder)
    cpu_rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state()
    buffers = {n: t.detach().clone() for n,t in model.named_buffers() if t is not None}
    fields = (model.backbone, model.backbone.base)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    initial = {n: p.detach().cpu().clone() for n, p in trainable.items()}
    optimizer = deepcopy(opt.state_dict())
    alignment = AlignmentState(model) if isinstance(model, Proposed) else None
    banks = alignment.state_dict() if alignment else None
    origins = read(folder/"parameter_origin_manifest.json")
    proofs = {}

    @torch.no_grad()
    def reset():
        for n, t in initial.items():
            trainable[n].copy_(t)
        for n, t in buffers.items():
            model.get_buffer(n).copy_(t)
        opt.load_state_dict(deepcopy(optimizer))
        opt.zero_grad(set_to_none=False)
        if alignment:
            alignment.load_state_dict(banks)
            model.proposals.clear()
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)

    try:
        for dtype, tolerance in (("fp32", (2e-5, 2e-4)), ("amp", (1e-3, 1e-2))):
            results = []
            for enable in (True, False):
                reset()
                for part in fields:
                    part.activation_checkpointing = enable
                scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=dtype=="amp")
                features = []
                def capture(_, args):
                    features.append(args[0].detach().float().cpu().clone())
                heads = [model.heads]
                if hasattr(model, "f_head"):
                    heads.append(model.f_head)
                hooks = [head.register_forward_pre_hook(capture) for head in heads]
                with EventStorage(), torch.amp.autocast("cuda", enabled=dtype=="amp"):
                    losses = model(dict(batch, images=batch["images"].clone()))
                for hook in hooks:
                    hook.remove()
                scaler.scale(sum(losses.values())).backward()
                scaler.unscale_(opt)
                if alignment:
                    assert_state(alignment.state_dict(), banks)
                steps = []
                with opt.register_step_post_hook(lambda *_: steps.append(True)):
                    scaler.step(opt)
                    scaler.update()
                if len(steps) != 1:
                    raise Blocked(f"Isolated {dtype} optimizer step was skipped")
                if alignment:
                    model.commit_banks(True)
                    if any(b.successful_step != 1 or int(b.data["updates"].max()) != 1
                           for b in model.banks.values()):
                        raise Blocked("Bank did not write each active slot exactly once")
                check_fixed(model, origins)
                result = {n: t.detach().float().cpu() for n,t in losses.items()}
                result.update({f"feature:{i}": t for i, t in enumerate(features)})
                result.update({f"grad:{n}": p.grad.detach().cpu().clone()
                               for n, p in trainable.items() if p.grad is not None})
                result.update({f"delta:{n}": p.detach().cpu()-initial[n] for n, p in trainable.items()})
                result.update({f"buffer:{n}": model.get_buffer(n).detach().cpu().clone() for n in buffers})
                if alignment:
                    result.update({f"bank:{role}:{n}": t.detach().cpu().clone()
                                   for role, b in model.banks.items() for n, t in b.data.items()})
                results.append(result)
            if results[0].keys() != results[1].keys():
                raise Blocked("AC parity changed the compared keys")
            atol, rtol = tolerance
            errors = {}
            for key, left in results[0].items():
                right = results[1][key]
                if left.is_floating_point():
                    torch.testing.assert_close(left, right, atol=atol, rtol=rtol, msg=lambda e: f"{key}: {e}")
                    errors[key] = float((left-right).abs().max())
                elif not torch.equal(left, right):
                    raise Blocked(f"AC parity changed {key}")
            proofs[dtype] = dict(atol=atol, rtol=rtol, max_abs_diff=errors)
    finally:
        for part in fields:
            part.activation_checkpointing = True
        reset()
    put(folder/"ac_parity.json", dict(scope="features_losses_gradients_deltas_buffers_banks_frozen", **proofs))


def assert_state(left, right):
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        for key in left:
            assert_state(left[key], right[key])
    elif isinstance(left, (tuple, list)) and type(left) is type(right) and len(left) == len(right):
        for x, y in zip(left, right, strict=True):
            assert_state(x, y)
    elif torch.is_tensor(left) and torch.is_tensor(right):
        torch.testing.assert_close(left.detach().cpu(), right.detach().cpu(), atol=0, rtol=0)
    elif type(left) is not type(right) or left != right:
        raise Blocked("Resume or bank state differs")


def inference_probe(model, raw, folder):
    batch = {k: v[:4] if isinstance(v, (list, tuple)) or torch.is_tensor(v) and v.ndim else v
             for k, v in raw.items()}
    model.eval()
    try:
        with torch.inference_mode():
            output = model(dict(batch, images=batch["images"].clone()))
            dim = 768 if isinstance(model, Proposed) else 1536
            if output.shape != (4, dim) or output.dtype != torch.float32 or not torch.isfinite(output).all():
                raise Blocked("Unexpected train-source inference shape, precision or finite result")
            if isinstance(model, Proposed) and not model.spec["afm"]:
                domain = torch.tensor([{"Aerial":0,"Ground":1}[v] for v in batch["viewids"]], device=model.device)
                x = model.preprocess_image(dict(batch, images=batch["images"].clone()))
                official = model.backbone.b1(model.backbone.base(x, batch["camids"], domain))
                reference = official[:,0]-official[:,1]
                actual = model.features(dict(batch, images=batch["images"].clone()))[0]
                torch.testing.assert_close(reference, actual, atol=1e-6, rtol=1e-6)
        put(folder/"inference_probe.json", {"shape": [4, dim], "source": "official_train",
            "fixed_subtraction_reference_checked": isinstance(model, Proposed) and not model.spec["afm"]})
    finally:
        model.train()


def resume_probe(train, loader, iterator, model, cfg, opt, schedule, scaler, consumed, folder):
    """Exercise the production restore path against a private shortened epoch."""
    from types import SimpleNamespace
    from fastreid.utils.env import RandomState
    from .trainer import AlignmentState

    identity = dict(scope="train-only-smoke", run=folder.name, spec_sha=digest(train.spec), ac=True, amp=True)
    stateful = {"optimizer": opt, **schedule, "grad_scaler": scaler, "random_state": RandomState()}
    if isinstance(model, Proposed) and model.banks:
        stateful["alignment_state"] = AlignmentState(model)
    state = dict(identity=identity, model=model.state_dict(), epoch=2, step=consumed,
                 sampler_seed=train.sampler._seed, **{k: v.state_dict() for k, v in stateful.items()})
    expected = next(iterator)
    restored = SimpleNamespace(model=model, spec={**train.spec, "checkpoint_period": 2},
        iters_per_epoch=consumed//2, identity=identity, sampler=train.sampler, data_loader=loader,
        _trainer=SimpleNamespace(), checkpointer=SimpleNamespace(checkpointables=stateful),
        check_frozen=lambda: check_fixed(model, read(folder/"parameter_origin_manifest.json")))
    # The scaler may skip initial iterations. The cut is defined by consumed batches.
    if consumed % 2:
        raise Blocked("Isolated checkpoint cut must end on an even batch count")
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)/"E002.pth"
        torch.save(state, path)
        checkpoint_sha = sha(path)
        # Require an actual mutation to be repaired by restore.
        with torch.no_grad():
            model.backbone.base.view_token_sky.zero_()
        restored.identity = identity | {"ac": False}
        try:
            Trainer.restore(restored, path)
        except Blocked:
            pass
        else:
            raise Blocked("An AC-off checkpoint identity was accepted")
        restored.identity = identity
        Trainer.restore(restored, path)
        snapshot = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert_state(model.state_dict(), snapshot["model"])
        for key, value in stateful.items():
            assert_state(value.state_dict(), snapshot[key])
        del snapshot
        resumed = next(restored._trainer._data_loader_iter)
        if expected["img_paths"] != resumed["img_paths"] or restored.start_epoch != 2:
            raise Blocked("Native sampler resumed at the wrong batch")
        if cfg.DATALOADER.NUM_WORKERS == 0:
            assert_state(expected["images"], resumed["images"])
    put(folder/"resume_probe.json", dict(sha256=checkpoint_sha, restored_epoch=2, consumed_batches=consumed,
        checkpointables=list(stateful), next_batch_image_paths_match=True,
        augmentation_matches=cfg.DATALOADER.NUM_WORKERS == 0, workers=cfg.DATALOADER.NUM_WORKERS,
        rejected_ac_identity=True, virtual_epoch_steps=consumed // 2))


def actual_smoke(spec, root, data, model, cfg, opt, folder):
    from types import SimpleNamespace
    from fastreid.utils.events import EventStorage

    train = SimpleNamespace(spec=spec, root=root, data=data)
    loader = Trainer.build_train_loader(train, cfg)
    if isinstance(model, Proposed):
        model.init_banks(data["identities"], data["sha256"], f"smoke:{folder.name}")
    iterator = iter(loader)
    first = next(iterator)
    inference_probe(model, first, folder)
    ac_parity(model, first, opt, folder)
    from itertools import chain
    schedule = build_lr_scheduler(cfg, opt, data["steps_per_epoch"])
    scaler = torch.amp.GradScaler("cuda")
    if not scaler.is_enabled():
        raise Blocked("AMP scaler disabled")
    origins = read(folder/"parameter_origin_manifest.json")
    step = 0

    def advanced(*_):
        nonlocal step
        step += 1

    hook = opt.register_step_post_hook(advanced)
    torch.cuda.reset_peak_memory_stats()
    names = ("backbone.base.view_token_sky", "backbone.base.view_token_ground", "afm.last.weight",
             "view_adv_head.0.weight", "mapper.aerial.fc2.weight", "mapper.ground.fc2.weight")
    probes = {n: p for n, p in model.named_parameters() if n in names}
    deltas = {n: p.detach().clone() for n, p in probes.items()}
    records = []
    total_calls = []
    native_calls = []
    if spec["native_visa"]:
        from fastreid.modeling.backbones import vision_transformer_multiview_ViSA as native

        original = native.checkpoint
        def observe(fn, *args, **kwargs):
            block = next((idx for idx, layer in enumerate(model.backbone.base.blocks, 1)
                          if any(value is layer for value in args)), None)
            block = 12 if fn is model.backbone.b1 else block
            if block and (kwargs.get("use_reentrant") is not False or kwargs.get("preserve_rng_state") is not True):
                raise Blocked("Native encoder checkpoint uses a different AC policy")
            def traced(*values):
                if block:
                    native_calls.append(block)
                return fn(*values)
            return original(traced, *args, **kwargs)
        observe_native = patch.object(native, "checkpoint", observe)
    else:
        observe_native = nullcontext()
    try:
        with observe_native, EventStorage() as storage:
            for idx, batch in enumerate(islice(chain((first,), iterator), 32), start=1):
                storage.iter = idx-1
                if len(batch["images"]) != spec["batch"]:
                    raise Blocked("The physical batch differs")
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda"):
                    loss = model(batch)
                    total = sum(loss.values())
                if not torch.isfinite(total):
                    raise Blocked("Nonfinite smoke loss")
                previous = step
                previous_scale = scaler.get_scale()
                scaler.scale(total).backward()
                scaler.unscale_(opt)
                grads = {n: float(p.grad.detach().float().norm()) if p.grad is not None else 0. for n, p in probes.items()}
                scaler.step(opt)
                scaler.update()
                applied = step != previous
                if isinstance(model, Proposed):
                    model.commit_banks(applied)
                    total_calls = model.ac_trace.copy()
                    if not all(row["checkpoint"] for row in model.forward_trace) or len(total_calls) <= 12:
                        raise Blocked("Proposed did not execute checkpoint recomputation through the last block")
                elif set(native_calls) != set(range(1, 13)) or len(native_calls) <= 12:
                    raise Blocked("Native Frozen control missed encoder checkpoint/recompute coverage")
                check_fixed(model, origins)
                if "warmup_sched" in schedule and scaler.get_scale() == previous_scale and applied:
                    schedule["warmup_sched"].step()
                record = dict(step=idx, successful_updates=step, scaler=scaler.get_scale(), applied=applied,
                              loss={n: float(v.detach()) for n, v in loss.items()},
                              gradients={k: v if torch.isfinite(torch.tensor(v)) else None for k, v in grads.items()})
                records.append(record)
                print(f"{spec['id']} | AC ON AMP ON | smoke {idx} | real optimizer steps {step}/5", flush=True)
                if step >= 5 and idx % 2 == 0:
                    break
    finally:
        hook.remove()
        put(folder/"gradients.json", records)
    if step < 5:
        raise Blocked("Fewer than five real optimizer steps")
    changed = {n: bool(torch.count_nonzero(p.detach()-deltas[n])) for n, p in probes.items()}
    if not all(changed.values()) or not all(any(r["applied"] and (r["gradients"].get(n) or 0) > 0 for r in records)
                                            for n in probes):
        raise Blocked(f"Missing nonzero training gradient or delta: {changed}")
    put(folder/"parameter_delta.json", changed)
    if isinstance(model, Proposed):
        put(folder/"forward_trace.json", model.forward_trace)
        put(folder/"bank_audit.json", {n: b.diagnostics(data["steps_per_epoch"]) for n,b in model.banks.items()})
    put(folder/"activation_checkpointing_audit.json", dict(scope="physical_smoke",
        block_calls=total_calls or native_calls,
        allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
        steps=step, ac=True, amp=True))
    resume_probe(train, loader, iterator, model, cfg, opt, schedule, scaler, idx, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("list", "audit", "smoke"))
    parser.add_argument("--dataset", choices=("CARGO", "LAGPeR"))
    parser.add_argument("--id", choices=V3_SPECS)
    parser.add_argument("--settings", type=Path)
    args = parser.parse_args()
    keys = [key for key, spec in V3_SPECS.items() if (not args.id or key == args.id)
            and (not args.dataset or spec["dataset"] == args.dataset)]
    if not keys:
        parser.error("No v3 experiment matches the requested filters")
    if args.stage == "list":
        states = read(ROOT/"registry/v3/tasks.json")["models"]
        for key in keys:
            print(key, states[key]["status"], "AC=ON AMP=ON Plain")
        return 0
    import yaml
    local = yaml.safe_load(args.settings.read_text(encoding="utf-8")) if args.settings else local_settings()
    torch.set_num_threads(3)
    failure = False
    for key in keys:
        folder = ROOT/".local"/"v3-audit"/key/uuid4().hex[:12]
        folder.mkdir(parents=True)
        info = dict(id=key, stage=args.stage, timestamp=datetime.now(timezone.utc).isoformat(),
                    source_sha={p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
        try:
            physical = args.stage == "smoke"
            if physical:
                require_cuda()
            with device_writer() if physical else nullcontext():
                spec, root, data, model, cfg, opt, wrapper, evidence = prepare(
                    key, local, folder, "cuda" if physical else "cpu")
                info.update(evidence)
                if physical:
                    actual_smoke(spec, root, data, model, cfg, opt, folder)
                del model, opt, wrapper
            info["status"] = "PHYSICAL_PROBE_PASS" if physical else "E0_AUDIT_PASS"
        except Exception as exc:
            failure = True
            info.update(status="BLOCKED_AUDIT", error=str(exc))
            (folder/"traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        put(folder/"audit.json", info)
        print(f"{key} | {info['status']} | {info.get('error', '')} | {folder}", flush=True)
    return int(failure)


if __name__ == "__main__":
    sys.exit(main())
