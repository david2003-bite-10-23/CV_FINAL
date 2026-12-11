"""Inference export, anonymous immutable HF downloads, and efficiency evidence."""
from pathlib import Path
import re
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

from .registry import now
from .settings import Blocked
from .spec import ROOT, digest, put, read, sha

WEIGHTS = ROOT / "weights" / "manifest.json"

def download(record, cache=None):
    from huggingface_hub import HfApi, hf_hub_download
    revision = record.get("revision", "")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise Blocked("HF revision is not a fixed commit SHA")
    info = HfApi().model_info(record["repo_id"], revision=revision, token=False)
    if info.private or info.gated or info.sha != revision:
        raise Blocked("HF artifact is private, gated, or points to a different revision")
    path = Path(hf_hub_download(record["repo_id"], record["path"], revision=revision, token=False,
                                cache_dir=cache))
    if path.stat().st_size != record.get("bytes") or sha(path) != record.get("sha256"):
        raise Blocked("Anonymous weight download has a wrong checksum or size")
    return path

def sample_input(spec=None):
    import torch
    data = torch.arange(3*256*128, dtype=torch.int32).remainder(256).float()
    batch = dict(images=data.reshape(1, 3, 256, 128).repeat(2, 1, 1, 1),
                 camids=torch.tensor([0, 1]), viewids=["Aerial", "Ground"])
    if spec and spec.get("dmgf"):
        depth = torch.linspace(0., 1., 256*128).reshape(1,1,256,128).repeat(2,1,1,1)
        mask = torch.zeros((2,5,256,128),dtype=torch.bool)
        mask[:, [0,2,3]] = True
        batch.update(pilot_depth=depth, pilot_mask=mask)
    return batch

def embedding(spec, identity, checkpoint, public=False, local=None):
    import torch
    if spec.get("schema") in ("v1.6-v3","v1.7-concat1536"):
        return v3_embedding(spec, identity, checkpoint, local)
    from .evaluation import load_model
    model, _ = load_model(spec, identity, checkpoint, public=public, device="cpu")
    with torch.inference_mode():
        return model(sample_input(spec)).detach()

def v3_embedding(spec, identity, checkpoint, local=None):
    import torch
    from safetensors.torch import load_file
    if spec.get("schema")=="v1.7-concat1536":
        from .final_1536.runtime import locked_model
    else:
        from .final_v3.runtime import locked_model
    from .settings import inputs, local_settings
    _, initialization, _ = inputs(spec, local if local is not None else local_settings())
    model = locked_model(spec, initialization, identity["num_classes"], "cpu", 0)[0]
    state = (load_file(str(checkpoint)) if str(checkpoint).endswith(".safetensors")
             else torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.inference_mode():
        return model(sample_input(spec)).detach()

def upload(spec, local, folder, checkpoint, lock, pulse):
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file
    settings = local.get("hf", {})
    repo_id = settings.get("repo_id", "")
    if not repo_id or not settings.get("redistribution_approved") or not settings.get("source_license"):
        raise Blocked("HF repo, repository permissions and redistribution approval are required")
    current = read(folder / "hf.json", {})
    if current.get("checkpoint_sha") == lock["weight_sha"] and current.get("repo_id") == repo_id:
        download(current)
        return current
    api = HfApi()
    info = api.model_info(repo_id, token=False)
    if info.private or info.gated:
        raise Blocked("HF destination must allow anonymous downloads")
    previous = embedding(spec, lock["identity"], checkpoint, local=local)
    with TemporaryDirectory() as temp:
        filename = Path(temp)/"model.safetensors"
        tensors = torch.load(checkpoint, weights_only=True, map_location="cpu")["model"]
        save_file({name: t.detach().contiguous().clone() for name,t in tensors.items()}, str(filename))
        del tensors
        expected = sha(filename)
        if current and (current.get("lock") != lock or current.get("sha256") != expected):
            raise Blocked("A storage move must preserve the verified run and inference bytes")
        result = embedding(spec, lock["identity"], filename, public=True, local=local)
        torch.testing.assert_close(previous, result, rtol=0, atol=0)
        target = f"{spec['dataset']}/{spec['model_id']}/{lock['run_id']}/model.safetensors"
        pulse(force=True)
        if api.file_exists(repo_id, target, revision=info.sha, token=False):
            from huggingface_hub import hf_hub_download
            existing = hf_hub_download(repo_id, target, revision=info.sha, token=False)
            if sha(existing) != expected:
                raise Blocked("HF destination already contains a different artifact")
            revision = info.sha
        else:
            revision = api.upload_file(path_or_fileobj=str(filename), path_in_repo=target, repo_id=repo_id,
                                       repo_type="model", token=True, parent_commit=info.sha).oid
        record = dict(experiment_id=spec["id"], model_id=spec["model_id"], dataset=spec["dataset"],
                      run_id=lock["run_id"], epoch=120, repo_id=repo_id, revision=revision, path=target,
                      bytes=filename.stat().st_size, sha256=expected, checkpoint_sha=lock["weight_sha"],
                      format="safetensors", code_commit=lock["identity"]["code_sha"],
                      resolved_config_sha=lock["identity"]["resolved_config_sha"], split_sha=lock["identity"]["manifest_sha"],
                      init_weight_sha=lock["identity"]["init_weight_sha"],
                      init_tensor_sha=lock["identity"].get("init_tensor_sha"), source_license=settings["source_license"],
                      verification_timestamp=now(), lock=lock)
        with TemporaryDirectory() as anonymous:
            restored = download(record, cache=anonymous)
            torch.testing.assert_close(previous, embedding(spec, lock["identity"], restored, public=True, local=local), rtol=0, atol=0)
        record.update(anonymous_download_verified=True, strict_load_verified=True, forward_equivalence_verified=True)
        if current and current != record:
            put(folder/"hf_history"/f"{current['revision']}.json", current)
        put(folder / "hf.json", record)
        pulse(force=True)
    return record

def benchmark(spec, folder, checkpoint, lock, pulse=None, session=None, order=None, public=False, lock_device=True):
    from contextlib import nullcontext
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from .benchmarking import BENCHMARK_WORKERS
    from .evaluation import device_info, load_model
    from .train import device_writer
    with (device_writer() if lock_device else nullcontext()), torch.inference_mode():
        model, cfg = load_model(spec, lock["identity"], checkpoint, public=public)
        if cfg.TEST.NUM_WORKERS != BENCHMARK_WORKERS:
            raise Blocked("Efficiency measurements require NUM_WORKERS=0")
        head_names = {name for name,_ in model.named_parameters() if "classifier" in name or ".cls_layer." in name}
        result = dict(run_id=lock["run_id"], weights_sha=lock["weight_sha"], hardware=device_info(),
                      measurement_code_sha=sha(__file__), dtype="FP32", batch=1, resolution=[256,128],
                      num_workers=BENCHMARK_WORKERS,
                      warmup=50, n_timed=200, repeats=1 if session else 2, session=session, order=order,
                      params_total=sum(x.numel() for x in model.parameters()),
                      params_trainable=sum(x.numel() for x in model.parameters() if x.requires_grad),
                      params_inference=sum(x.numel() for n,x in model.named_parameters() if n not in head_names),
                      flops_definition="PyTorch flop_counter supported operators, FLOPs count multiply and add",
                      unsupported_ops=["indexing/selection", "some graph, normalization and attention operators"],
                      view={}, canonical=False, timestamp=now())
        sample = sample_input(spec)
        for view_index, view in enumerate(sample["viewids"]):
            example = dict(images=sample["images"][view_index:view_index+1].cuda(),
                           camids=sample["camids"][view_index:view_index+1].cuda(), viewids=[view])
            if spec.get("dmgf"):
                for key in ("pilot_depth", "pilot_mask"):
                    example[key] = sample[key][view_index:view_index+1].cuda()
            model_input = lambda: dict(example, images=example["images"].clone())
            # Clone outside the timers: model normalizes input in-place.
            with FlopCounterMode(display=False) as counter:
                model(model_input())
            raw = []
            torch.cuda.reset_peak_memory_stats()
            for _ in range(result["repeats"]):
                for _ in range(50):
                    model(model_input())
                torch.cuda.synchronize()
                for _ in range(200):
                    batch = model_input()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    model(batch)
                    end.record()
                    end.synchronize()
                    raw.append(start.elapsed_time(end))
            flops = counter.get_total_flops()
            result["view"][view] = dict(gflops=flops/1e9, gmacs=flops/2e9,
                latency_median_ms=median(raw), latency_mean_ms=mean(raw), latency_stdev_ms=stdev(raw),
                latency_p95_ms=sorted(raw)[int(.95*(len(raw)-1))], samples_ms=raw,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            if pulse:
                pulse()
    if not session:
        put(folder / "efficiency.json", result)
    return result

def locate_record(dataset, model):
    for item in read(WEIGHTS, []):
        if item["dataset"] == dataset and item["model_id"] == model and item["anonymous_download_verified"]:
            return item
    raise Blocked(f"Verified public model unavailable for {dataset}/{model}")
