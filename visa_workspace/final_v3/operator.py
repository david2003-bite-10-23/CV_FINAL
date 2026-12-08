"""Versioned E120 v3 lease, training and Plain-only evaluation entry points."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from ..datasets import test_manifest
from ..evaluation import checkpoint_proof, device_info, distance, evaluator_sha, extract, score
from ..registry import Registry, initial, now, process, target
from ..run_identity import machine_id
from ..settings import Blocked, dataset_inputs, inputs
from ..spec import ROOT, V3_SPECS, digest, put, read, sha
from ..train import device_writer, execute, require_cuda, training_workers
from ..workspace import folder_for
from .gates import require_ready
from .runtime import locked_model


def evaluation_identity():
    pkg = Path(__file__).parent
    return digest([evaluator_sha(), *[sha(pkg/name) for name in ("model.py", "runtime.py", "operator.py")]])


def native_plain(spec, folder, local, registry, owner, row):
    weight, lock, train = checkpoint_proof(folder, spec, row["run_id"])
    lock.update(methods=["plain"], evaluator_sha=evaluation_identity())
    root, _ = dataset_inputs(spec, local)
    test = test_manifest(spec, root, train)
    lock["test_split_sha"] = test["sha256"]
    registry.owned_update(spec["id"], owner, row["lease_id"], phase="evaluating_plain",
                          current_epoch=120, final_allowlist=lock)
    require_cuda()
    _, initialization, _ = inputs(spec, local)
    report = folder/"plain.json"
    if report.exists():
        raise Blocked("Preserving the existing Plain result")
    with device_writer(), torch.inference_mode():
        model, cfg, _, _ = locked_model(spec, initialization, lock["identity"]["num_classes"], "cuda",
                                       training_workers(spec, local))
        payload = torch.load(weight, weights_only=True, map_location="cpu")
        model.load_state_dict(payload["model"], strict=True)
        del payload
        model.eval()
        features, seconds = extract(model, cfg, root, test, folder/"v3_features.npz", digest(lock))
        rows = []
        visual = {}
        for protocol, split in test["protocols"].items():
            q, g = split["query"], split["gallery"]
            packed = q+g
            values = np.stack([features[r[0]] for r in packed])
            dist = distance(values, len(q), "plain")
            result = score(dist, np.asarray([r[1] for r in packed]), np.asarray([r[2] for r in packed]), len(q))
            if result["n_valid_query"] != split["valid_queries"]:
                raise Blocked("Official valid queries do not match")
            rows.append(dict(result, dataset=spec["dataset"], experiment_id=spec["id"], model_id=spec["model_id"],
                             protocol=protocol, postproc="plain", run_id=lock["run_id"], epoch=120,
                             seed=spec["seed"], group_ids=[spec["group"]], source_kind="official",
                             split="official_test", verification_level="raw", n_query=len(q), n_gallery=len(g),
                             split_sha=test["sha256"], checkpoint_sha=lock["weight_sha"], evaluator_sha=lock["evaluator_sha"],
                             code_sha=lock["identity"]["code_sha"], resolved_config_sha=lock["identity"]["resolved_config_sha"],
                             global_step=lock["step"], hardware_id=digest(device_info()), timestamp=now(),
                             extraction_seconds=seconds, readout=spec["readout"]))
            visual[protocol] = private_examples(root, folder, protocol, q, g, dist, test["sha256"])
        put(report, rows)
        put(folder/"v3_private_visualization.json", dict(split_sha=test["sha256"], checkpoint=lock["weight_sha"],
                                                        protocols=visual))


def private_examples(root, folder, protocol, query, gallery, distances, split_sha):
    from random import Random
    from scripts.retrieval_figures import render, token

    directory = folder/"private"/"plain-retrieval"
    directory.mkdir(parents=True, exist_ok=True)
    gallery_pid = np.asarray([r[1] for r in gallery])
    gallery_cam = np.asarray([r[2] for r in gallery])
    buckets = {False: [], True: []}
    for i, (path, pid, cam, view) in enumerate(query):
        keep = np.flatnonzero((gallery_pid != pid) | (gallery_cam != cam))
        if not (gallery_pid[keep] == pid).any():
            continue
        top = keep[np.argsort(distances[i, keep])[:10]]
        match = gallery_pid[top] == pid
        buckets[bool(match[0])].append((path, pid, view, top, match))
    rng = Random(0)
    entries = []
    for success, bucket in buckets.items():
        for path,pid,view,top,match in rng.sample(bucket, min(3,len(bucket))):
            query_id = token(path, split_sha)
            filename = f"{protocol}-{query_id}.png"
            render([(protocol,path,[(gallery[j][0],bool(ok)) for j,ok in zip(top,match,strict=True)])],
                   root,directory/filename)
            entries.append(dict(query=query_id, file=filename, pid=int(pid), view=view, hit=success,
                top=[dict(rank=i, image=token(gallery[j][0], split_sha), view=gallery[j][3], correct=bool(ok))
                     for i,(j,ok) in enumerate(zip(top,match,strict=True),1)]))
    return entries


def approved_spec(reg, spec):
    ref = process(ROOT, "ls-remote", reg.url, "refs/heads/main").stdout.split()[0]
    source = process(ROOT, "show", f"{ref}:registry/experiments/{spec['id']}.json", check=False)
    if source.returncode:
        raise Blocked("The reviewed v3 registry spec must be on GitHub main before registration")
    import json
    if json.loads(source.stdout) != spec:
        raise Blocked("The main-branch registry spec differs")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "claim", "train", "resume", "plain", "queue"))
    parser.add_argument("--id", choices=V3_SPECS)
    parser.add_argument("--dataset", choices=("CARGO", "LAGPeR"))
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--settings", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.stage == "queue":
            if args.id or not args.dataset:
                parser.error("queue requires --dataset and takes no --id")
            selected = [p for p in V3_SPECS.values() if p["dataset"] == args.dataset and p["frozen"] == args.frozen]
            for spec in selected:
                require_ready(spec)
            for spec in selected:
                cmd = ["--id", spec["id"], "--settings", str(args.settings)]
                for stage in ("register", "claim", "train"):
                    if result := main([stage, *cmd]):
                        return result
            return 0
        if not args.id or args.dataset or args.frozen:
            parser.error("choose a single --id for the requested stage")
        spec = V3_SPECS[args.id]
        require_ready(spec)
        import yaml
        local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
        url, owner = target(local)
        registry = Registry(url)
        key = spec["id"]
        if args.stage == "register":
            approved_spec(registry, spec)
            registry.update(key, lambda row: initial(spec) if row is None else row,
                            lambda actual, proposed: actual == proposed, create=True)
            return 0
        if args.stage == "claim":
            registry.claim(key, owner)
            return 0
        row = registry.snapshot(include_v3=True)[1].get(key, {})
        if row.get("owner") != owner or row.get("status") != "RUNNING" or not row.get("lease_id"):
            raise Blocked("An owned v3 lease is required")
        if row.get("phase") in ("blocked", "paused"):
            raise Blocked("Resume the owned lease before running a stage")
        folder = folder_for(local, key, row["run_id"])
        if args.stage == "plain":
            native_plain(spec, folder, local, registry, owner, row)
            return 0
        prior = list(folder.glob("E[0-9][0-9][0-9].pth"))
        if bool(prior) != (args.stage == "resume"):
            raise Blocked("Choose resume only for a matching existing checkpoint")
        from ..console import emit
        head = row.get("training_head") or process(ROOT, "rev-parse", "HEAD").stdout.strip()
        machine = machine_id()
        registry.owned_update(key, owner, row["lease_id"], phase="preflight",
                              training_head=head, training_machine=machine)

        def pulse(epoch, phase):
            registry.owned_update(key, owner, row["lease_id"], phase=phase,
                                  current_epoch=epoch, training_started=True)
        print(f"{key} | AC=ON | AMP=ON | {args.stage}", flush=True)
        execute(spec, local, folder, heartbeat=pulse, training_head=head, run_id=row["run_id"], progress=emit)
        return 0
    except (Blocked, RuntimeError, ValueError, OSError) as exc:
        print(f"BLOCKED | {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
