"""Validate and collect the versioned LAGPeR retrieval appendix."""
import math

from .settings import Blocked
from .spec import SPECS, read, sha


PROFILE = "lagper-retrieval-e20-v1"


def appendix(root):
    """Bind every released row to the original published E120 and test protocol."""
    reports = sorted((root/"results/retrieval"/PROFILE).glob("*/*/results.json"))
    if not reports:
        return []
    config_path = root/f"protocols/{PROFILE}.json"
    config = read(config_path)
    params = config["parameters"]
    expected_keys = {f"{p}/{m}" for p in config["protocols"] for m in params}
    collected = []
    for path in reports:
        key, run_id = path.parent.parent.name, path.parent.name
        spec = SPECS.get(key, {})
        result = read(path)
        lock = result["lock"]
        original = root/"results/runs"/key/run_id
        identity = read(original/"evaluation_identity.json", {})
        counts = read(original/"test_summary.json", {}).get("protocols", {})
        comparable = {
            "experiment_id": key, "run_id": run_id, "profile_id": PROFILE,
            "profile_sha": sha(config_path), "checkpoint_sha": identity.get("checkpoint_sha"),
            "test_split_sha": identity.get("test_manifest_sha"),
            "original_evaluator_sha": identity.get("evaluator_sha"),
            "resolved_config_sha": identity.get("resolved_config_sha"),
            "global_step": identity.get("global_step"), "epoch": 120, "split": "official_test",
            "model_id": spec.get("model_id"), "expert_top_k": spec.get("expert_top_k"),
            "dataset": "LAGPeR",
        }
        if (spec.get("dataset") != "LAGPeR" or not identity or not counts
                or not result.get("complete") or result["parameters"] != params
                or set(result["rows"]) != expected_keys
                or any(lock.get(k) != v for k, v in comparable.items())
                or read(path.with_name("eval_lock.json")) != lock):
            raise Blocked(f"Invalid LAGPeR retrieval archive: {key}/{run_id}")
        for method in params:
            old = {r["protocol"]: r for r in read(original/f"{method}.json")}
            for protocol in config["protocols"]:
                row = result["rows"][f"{protocol}/{method}"]
                expected = dict(counts[protocol], protocol=protocol, method=method, params=params[method])
                fields = ("rank1_pct", "map_pct")
                if (any(row.get(k) != v for k, v in expected.items())
                        or row["previous"] != {k: old[protocol][k] for k in fields}
                        or not math.isfinite(row["postprocessing_seconds"]) or row["postprocessing_seconds"] <= 0
                        or any(not 0 <= row[k] <= 100 or not math.isclose(
                            row["delta_pp"][k], row[k] - row["previous"][k], abs_tol=1e-10) for k in fields)):
                    raise Blocked(f"Invalid LAGPeR retrieval row: {key}/{protocol}/{method}")
                collected.append(dict(experiment_id=key, run_id=run_id, expert_top_k=lock["expert_top_k"],
                                      checkpoint_sha=lock["checkpoint_sha"], test_split_sha=lock["test_split_sha"],
                                      profile=PROFILE, evidence=path.relative_to(root).as_posix(), **row))
    return collected
