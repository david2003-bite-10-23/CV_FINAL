"""Replay legacy Plain with the exact evaluator in an extracted original source revision."""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True)
    parser.add_argument("--source", required=True, type=Path, help="Extracted original training source")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-weight", type=Path)
    parser.add_argument("--verify-source", action="store_true", help="Only verify locked source and config")
    args = parser.parse_args(argv)

    import json
    submission = Path(__file__).resolve().parents[1]
    manifest = json.loads((submission/"registry/paper_experiments.json").read_text(encoding="utf-8"))
    spec_row = next((r for r in manifest["experiments"] if r["experiment_id"] == args.id), None)
    if not spec_row or spec_row["model_id"] not in {"M00","M01","M02","M03"}:
        parser.error("Choose a legacy paper ID listed in the submission manifest")
    record = next(r for r in json.loads((submission/"weights/manifest.json").read_text(encoding="utf-8"))
                  if r["experiment_id"] == args.id and r["run_id"] == spec_row["run_id"])
    committed = json.loads((submission/spec_row["evidence"]["plain.json"]["path"]).read_text(encoding="utf-8"))
    source, output = args.source.resolve(), args.output.resolve()
    if not (source/"visa_workspace"/"evaluation.py").is_file():
        parser.error("Source must contain the original visa_workspace evaluator")
    if any(output.is_relative_to(root) and not output.is_relative_to(root/".local")
           for root in (submission, source)):
        parser.error("Output must be in .local or outside both source trees")

    sys.path.insert(0, str(source))
    import numpy as np
    from visa_workspace.artifacts import download
    from visa_workspace.datasets import test_manifest, train_manifest
    from visa_workspace.evaluation import distance, evaluator_sha, extract, load_model, score
    from visa_workspace.spec import SPECS, digest, sha
    from visa_workspace.train import require_cuda

    spec = SPECS.get(args.id)
    lock = record["lock"]
    if not spec or digest(spec) != lock["spec_sha"] or evaluator_sha() != lock["evaluator_sha"]:
        print("BLOCKED | supplied source does not match the recorded spec and evaluator", file=sys.stderr)
        return 2
    if args.verify_source:
        print(f"{args.id} | recorded evaluator and config match {spec_row['training_commit']}", flush=True)
        return 0
    if args.local_weight is None:
        weight = download(record)
    else:
        weight = args.local_weight.resolve()
        if weight.suffix != ".safetensors" or weight.stat().st_size != record["bytes"] or sha(weight) != record["sha256"]:
            print("BLOCKED | local weight differs from the published artifact", file=sys.stderr)
            return 2
    print(f"{args.id} | evaluator, experiment config and weight SHA256 verified", flush=True)
    data = args.dataset_root.resolve()
    train = train_manifest(spec, data, lock["step"]//120)
    if train["sha256"] != lock["identity"]["manifest_sha"]:
        print("BLOCKED | train split differs from the original run", file=sys.stderr)
        return 2
    test = test_manifest(spec, data, train)
    if test["sha256"] != lock["test_split_sha"]:
        print("BLOCKED | test split differs from the original run", file=sys.stderr)
        return 2

    require_cuda()
    output.mkdir(parents=True, exist_ok=True)
    model, cfg = load_model(spec, lock["identity"], weight, public=True)
    features, seconds = extract(model, cfg, data, test, output/f"{args.id}_features.npz", f"legacy-{record['sha256']}")
    rows = []
    for expected in committed:
        proto = expected["protocol"]
        split = test["protocols"][proto]
        query, gallery = split["query"], split["gallery"]
        entries = query + gallery
        values = np.stack([features[r[0]] for r in entries])
        actual = score(distance(values, len(query), "plain"), np.asarray([r[1] for r in entries]),
                       np.asarray([r[2] for r in entries]), len(query))
        matches = (actual["n_valid_query"] == expected["n_valid_query"] and
                   all(abs(actual[k]-expected[k]) < 0.01 for k in ("rank1_pct","map_pct")))
        rows.append(dict(protocol=proto, actual=actual, recorded=expected, match=matches))
        print(f"{args.id} {proto} | Rank-1 {actual['rank1_pct']:.2f} | mAP {actual['map_pct']:.2f}", flush=True)
    matched = all(row["match"] for row in rows)
    report = dict(experiment_id=args.id, run_id=record["run_id"], weight_sha256=record["sha256"],
                  evaluator_sha=lock["evaluator_sha"], extraction_seconds=seconds, rows=rows, match=matched)
    (output/f"{args.id}_legacy_replay.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"{args.id} | {'MATCH' if matched else 'MISMATCH'}", flush=True)
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
