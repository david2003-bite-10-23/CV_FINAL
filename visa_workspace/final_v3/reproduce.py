"""Reproduce a published paper E120 Plain result from its public HF weight.

Downloads the fixed-revision weight anonymously, checks its size and SHA256, checks that the local
dataset gives the recorded train/test split, rebuilds the model with the same v3 runtime as the
official Plain evaluation, and compares every protocol with the committed plain.json.

Kept outside operator.py, whose bytes are part of the v3 evaluation identity.
"""
import argparse
import json
from pathlib import Path
import sys

from ..settings import Blocked
from ..spec import PAPER_SPECS, PAPER_LEGACY, ROOT, digest, read, sha

TOLERANCE_PCT = 0.01


def compare(reproduced, committed, tolerance=TOLERANCE_PCT):
    """Return per-protocol rows and whether every Rank-1 and mAP is within tolerance."""
    if set(reproduced) != set(committed):
        raise Blocked("Reproduced protocols differ from the committed result")
    rows, match = [], True
    for protocol, result in reproduced.items():
        recorded = committed[protocol]
        delta = {name: result[name] - recorded[name] for name in ("rank1_pct", "map_pct")}
        match &= all(abs(value) < tolerance for value in delta.values())
        rows.append(dict(protocol=protocol, rank1_pct=result["rank1_pct"], map_pct=result["map_pct"],
                         committed_rank1_pct=recorded["rank1_pct"], committed_map_pct=recorded["map_pct"],
                         delta_rank1_pct=delta["rank1_pct"], delta_map_pct=delta["map_pct"]))
    return rows, match


def reproduce(key, local, output, examples=False, benchmark=False, local_weight=None):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from ..artifacts import download, locate_record
    from ..datasets import test_manifest, train_manifest
    from ..evaluation import distance, extract, score
    from ..settings import dataset_inputs, inputs
    from ..train import require_cuda, training_workers
    from .runtime import locked_model

    spec = PAPER_SPECS[key]
    legacy = key in PAPER_LEGACY
    record = locate_record(spec["dataset"], spec["model_id"])
    if record["experiment_id"] != key:
        raise Blocked(f"Published {spec['dataset']}/{spec['model_id']} weight belongs to another experiment")
    lock = record["lock"]
    if digest(spec) != lock["spec_sha"]:
        raise Blocked("Model spec does not match the published run")
    from ..evaluation import evaluator_sha
    from .operator import evaluation_identity
    current_evaluator = evaluator_sha() if legacy else evaluation_identity()
    if legacy and not benchmark and current_evaluator != lock["evaluator_sha"]:
        raise Blocked(f"Legacy evaluator differs from the published run. See training commit {lock['identity']['code_sha']}.")

    committed_path = ROOT/"results/runs"/key/record["run_id"]/"plain.json"
    committed = {row["protocol"]: row for row in read(committed_path, [])}
    if not committed:
        raise Blocked(f"No committed Plain result at {committed_path.relative_to(ROOT)}")
    print(f"{key} | {record['repo_id']}@{record['revision'][:12]} {record['path']}", flush=True)
    if local_weight is None:
        weight = download(record)
        source = "anonymous HF artifact"
    else:
        weight = local_weight
        if weight.suffix != ".safetensors" or weight.stat().st_size != record["bytes"] or sha(weight) != record["sha256"]:
            raise Blocked("Local inference file differs from the published safetensors size or SHA256")
        source = "local copy of the published weights"
    print(f"{key} | {source}: size and SHA256 verified", flush=True)
    root, _ = dataset_inputs(spec, local)
    train = train_manifest(spec, root, lock["step"]//120)
    if train["sha256"] != lock["identity"]["manifest_sha"]:
        raise Blocked("Local dataset train split has the wrong fingerprint")
    require_cuda()
    with torch.inference_mode():
        if legacy:
            from ..evaluation import load_model
            model, cfg = load_model(spec, lock["identity"], weight, public=True)
        else:
            _, initialization, _ = inputs(spec, local)
            model, cfg, _, _ = locked_model(spec, initialization, lock["identity"]["num_classes"], "cuda",
                                           training_workers(spec, local))
            model.load_state_dict(load_file(str(weight)), strict=True)
            model.eval()
        if benchmark:
            from .efficiency import measure
            measure(model, weight, output/key)
            return True
        test = test_manifest(spec, root, train)
        if test["sha256"] != lock["test_split_sha"]:
            raise Blocked("Local official test split has the wrong fingerprint")
        print(f"{key} | train and official test split fingerprints match", flush=True)
        features, seconds = extract(model, cfg, root, test, output/f"{key}_features.npz",
                                    f"reproduce-{record['sha256']}")
    reproduced = {}
    for protocol, split in test["protocols"].items():
        query, gallery = split["query"], split["gallery"]
        packed = query + gallery
        values = np.stack([features[row[0]] for row in packed])
        distances = distance(values, len(query), "plain")
        reproduced[protocol] = score(distances, np.asarray([r[1] for r in packed]),
                                     np.asarray([r[2] for r in packed]), len(query))
        if examples:
            from .operator import private_examples
            private_examples(root, output/key, protocol, query, gallery, distances, test["sha256"])
        if reproduced[protocol]["n_valid_query"] != split["valid_queries"]:
            raise Blocked("Official valid queries do not match")
    rows, match = compare(reproduced, committed)
    for row in rows:
        print(f"{key} | {row['protocol']}: reproduced {row['rank1_pct']:.2f} / {row['map_pct']:.2f}, "
              f"committed {row['committed_rank1_pct']:.2f} / {row['committed_map_pct']:.2f}", flush=True)
    report = dict(experiment_id=key, run_id=record["run_id"], repo_id=record["repo_id"], revision=record["revision"],
                  weight_sha256=record["sha256"], weight_source=source, extraction_seconds=seconds, tolerance_pct=TOLERANCE_PCT,
                  replay_evaluator_sha=current_evaluator, recorded_evaluator_sha=lock["evaluator_sha"],
                  rows=rows, match=match)
    (output/f"{key}_reproduce.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{key} | {'MATCH' if match else 'MISMATCH'}", flush=True)
    return match


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", choices=sorted(PAPER_SPECS), nargs="+", required=True)
    parser.add_argument("--settings", required=True, type=Path,
                        help="local.yaml with datasets.<name>.root and initialization weights")
    parser.add_argument("--output", type=Path, default=ROOT/".local"/"reproduce")
    parser.add_argument("--local-weight", type=Path, help="Verify and reuse a cached published safetensors file for a single ID")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="One local canonical-procedure GPU measurement without registry writes")
    mode.add_argument("--private-examples", action="store_true", help="Write local success and failure retrieval examples")
    args = parser.parse_args(argv)
    if args.local_weight and len(args.id) != 1:
        parser.error("--local-weight requires a single experiment ID")
    try:
        import yaml
        local = yaml.safe_load(args.settings.read_text(encoding="utf-8"))
        output = args.output.resolve()
        if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT/".local"):
            raise Blocked("Choose an output directory under .local or outside the repository")
        output.mkdir(parents=True, exist_ok=True)
        results = [reproduce(key, local, output, args.private_examples, args.benchmark, args.local_weight) for key in args.id]
        return 0 if all(results) else 1
    except (Blocked, RuntimeError, ValueError, OSError) as exc:
        print(f"BLOCKED | {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
