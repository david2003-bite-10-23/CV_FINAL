"""The v3 canonical efficiency protocol and independent GPU measurement."""
import argparse
from pathlib import Path
from statistics import mean, median, stdev
from uuid import uuid4

from ..benchmarking import conditions, hardware_lock, hardware_profile
from ..registry import Registry, now, target
from ..settings import Blocked
from ..spec import CONCAT_SPECS, FORMAL_MAIN, FORMAL_SPECS, ROOT, SPECS, V3_EFFICIENCY_TASK, digest, put, read, sha

# Every model in the README score tables needs the same measurement, including baselines outside the v3 matrix.
EFFICIENCY_MAIN = FORMAL_MAIN | {"C-F-PV4", "L-R0", "L-F-PV4"}


def measure(model, checkpoint, folder):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from torch.utils.flop_counter import FlopCounterMode
    from ..train import device_writer

    with device_writer(), torch.inference_mode():
        model.eval()
        result = dict(project_task=V3_EFFICIENCY_TASK, weights_sha=sha(checkpoint), hardware=hardware_profile(),
                      dtype="FP32", num_workers=0, warmup=100, samples=500, rounds=5, views={},
                      params_total=sum(p.numel() for p in model.parameters()),
                      params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      convention="MAC x2 via torch FlopCounterMode; unsupported ops remain uncounted",
                      unsupported_ops=["indexing", "sorting", "unregistered custom operations"])
        gen = torch.Generator(device="cuda").manual_seed(0)
        tracked = {p.untyped_storage().data_ptr() for p in model.parameters()}
        active = set()
        class ObserveParameters(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                for item in tree_leaves((args, kwargs)):
                    if isinstance(item, torch.Tensor):
                        address = item.untyped_storage().data_ptr()
                        if address in tracked:
                            active.add(address)
                return func(*args, **kwargs)
        try:
            for view in ("Aerial", "Ground"):
                for n in (1, 64):
                    x = torch.randint(0, 256, (n, 3, 256, 128), generator=gen, device="cuda").float()
                    cams = torch.zeros(n, dtype=torch.long, device="cuda")

                    def batch():
                        return dict(images=x.clone(), camids=cams, viewids=[view]*n)

                    with FlopCounterMode(display=False) as count, ObserveParameters():
                        model(batch())
                    samples, telemetry = [], []
                    torch.cuda.reset_peak_memory_stats()
                    starter = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    for _ in range(5):
                        telemetry.append(conditions())
                        for _ in range(100):
                            model(batch())
                        torch.cuda.synchronize()
                        raw = []
                        for _ in range(500):
                            item = batch()
                            starter.record()
                            model(item)
                            end.record()
                            end.synchronize()
                            raw.append(starter.elapsed_time(end))
                        samples.append(raw)
                    all_samples = sorted(t for r in samples for t in r)
                    result["views"][f"{view}/B{n}"] = dict(
                        gflops=count.get_total_flops()/1e9, mean_ms=mean(all_samples), median_ms=median(all_samples),
                        p95_ms=all_samples[int(.95*(len(all_samples)-1))], sd_ms=stdev(all_samples),
                        throughput=n*1000/mean(all_samples), raw_ms=samples, telemetry=telemetry,
                        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        except torch.OutOfMemoryError:
            result["status"] = "BLOCKED_OOM"
            put(folder/"efficiency_v3_probe.json", result)
            raise
        result["params_inference_active"] = sum(p.numel() for p in model.parameters()
                                               if p.untyped_storage().data_ptr() in active)
        put(folder/"efficiency_v3_probe.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("status", "register", "claim", "measure"))
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--id", choices=sorted(EFFICIENCY_MAIN))
    args = parser.parse_args()
    policy = read(ROOT/"registry/v3/tasks.json")["efficiency"]
    if args.stage == "status":
        print(f"{V3_EFFICIENCY_TASK} | {policy['status']} | {len(EFFICIENCY_MAIN)} model slots")
        return 0
    if not args.settings or not policy["owner"] or not hardware_lock():
        raise Blocked("Assign the canonical benchmark owner and hardware through the reviewed registry first")
    import yaml
    local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
    url, owner = target(local)
    profile = hardware_profile()
    if policy["owner"] != owner or profile != hardware_lock():
        raise Blocked("Efficiency requires the assigned operator and single hardware profile")
    registry = Registry(url)
    if args.stage == "register":
        def make(old):
            return old or dict(id=V3_EFFICIENCY_TASK, status="TODO", phase="ready", owner=None,
                               lease_id=None, profile_sha=digest(profile), measured=[])
        registry.update(V3_EFFICIENCY_TASK, make, lambda a,b: a == b, create=True)
    elif args.stage == "claim":
        def claim(old):
            if old["status"] != "TODO" or old["profile_sha"] != digest(profile):
                raise Blocked("The independent efficiency task is already assigned or bound to another machine")
            return dict(old, status="RUNNING", phase="efficiency", owner=owner,
                        lease_id=uuid4().hex, heartbeat_at=now())
        registry.update(V3_EFFICIENCY_TASK, claim, lambda a,b: a == b)
    else:
        if not args.id:
            parser.error("measure requires a canonical --id")
        from tempfile import TemporaryDirectory
        from .operator import evaluation_identity
        from .runtime import locked_model
        from ..evaluation import load_model
        from ..settings import inputs
        from ..workspace import folder_for, locked_weight
        import torch

        with TemporaryDirectory() as directory:
            from ..registry import process
            process(directory, "init", "-q")
            registry.fetch(directory)
            task = read(registry.state(directory, V3_EFFICIENCY_TASK), {})
            row = read(registry.state(directory, args.id), {})
        if task.get("owner") != owner or task.get("status") != "RUNNING" or task.get("profile_sha") != digest(profile):
            raise Blocked("Measurement requires the confirmed v3 efficiency lease")
        if not row.get("final_allowlist") or row.get("current_epoch") != 120:
            raise Blocked("This model has no fixed E120 for measurement")
        key = args.id
        spec = FORMAL_SPECS[key] if key in FORMAL_SPECS else SPECS[key]
        folder = folder_for(local, key, row["run_id"])
        cp, lock, _, public = locked_weight(spec, folder, row, local,
                                           verify_train_split=False, verify_evaluator=False)
        if key in CONCAT_SPECS:
            from ..final_1536.operator import evaluation_identity, idle_gpu
            from ..final_1536.runtime import locked_model
            idle_gpu()
        if key in FORMAL_SPECS:
            if lock["evaluator_sha"] != evaluation_identity():
                raise Blocked("Published v3 measurement code and audit checkout differ")
            _, initial, _ = inputs(spec, local)
            model, _, _, _ = locked_model(spec, initial, lock["identity"]["num_classes"], "cuda", 0)
            if public and cp.suffix == ".safetensors":
                from safetensors.torch import load_file
                weights = load_file(str(cp))
            else:
                weights = torch.load(cp, weights_only=True, map_location="cpu")
                weights = weights if public else weights["model"]
            model.load_state_dict(weights, strict=True)
        else:
            model, _ = load_model(spec, lock["identity"], cp, public=public)
        out = ROOT/".local"/"v3-efficiency"/key/uuid4().hex
        out.mkdir(parents=True)
        print(f"Measurement evidence | {out}", flush=True)
        raw=measure(model, cp, out)
        if key in CONCAT_SPECS:
            from ..benchmarking import publish_measurement, published_measurement
            if not published_measurement(spec,lock):
                views={name:dict(row,latency_median_ms=row["median_ms"]) for name,row in raw.pop("views").items()}
                raw.update(record_schema="canonical-1536-v1",canonical=True,run_id=lock["run_id"],weights_sha=lock["weight_sha"],
                           inference_sha=sha(cp),feature_dim=1536,profile_sha256=digest(profile),
                           measurement_code_sha=sha(__file__),view=views)
                put(out/"efficiency_canonical.json",raw)
                publish_measurement(spec,lock,raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
