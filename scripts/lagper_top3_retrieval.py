"""Reproduce the published LAGPeR M00 retrieval appendix from the original E120 cache."""
import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "L-R0-OFFICIAL"
RUN_ID = "0a3872dd32a54ac78743f45b9bed361b"
TRAINING_HEAD = "db5fc98aa5f0514ae038a6ee53f0d80a2c76b50d"
PROFILE = "lagper-retrieval-e20-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path, help="Original Top-3 worktree with local E120 evidence")
    parser.add_argument("--preflight", action="store_true", help="Verify the inputs and cache without scoring")
    args = parser.parse_args()
    workspace = args.workspace.resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True).strip()
    if head != TRAINING_HEAD:
        parser.exit(2, f"Top-3 E120 evaluator requires the original revision {TRAINING_HEAD}\n")

    # The original resolved schema and evaluator are part of the cache identity.
    sys.path.insert(0, str(workspace))
    from visa_workspace.settings import Blocked
    from visa_workspace.spec import read, sha

    published = ROOT/"results/retrieval"/PROFILE/EXPERIMENT/RUN_ID/"eval_lock.json"
    proof = read(published)
    original = workspace/".local/runs"/EXPERIMENT/RUN_ID
    receipt = read(original/"E120.manifest.json")
    runner = ROOT/"visa_workspace/lagper_retrieval.py"
    profile = ROOT/"protocols"/f"{PROFILE}.json"
    if (not receipt or receipt.get("sha256") != proof["checkpoint_sha"]
            or sha(runner) != proof["runner_sha"] or sha(profile) != proof["profile_sha"]):
        parser.exit(2, "E120 checkpoint, published postprocessor or retrieval profile differs from the release\n")
    spec = importlib.util.spec_from_file_location("visa_workspace.lagper_retrieval", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PROFILE = profile
    args.workspace = workspace
    args.id = EXPERIMENT
    args.run_id = RUN_ID
    warnings.filterwarnings("ignore", message=r"Cython rank evaluation .* is unavailable.*",
                            category=UserWarning, module=r"fastreid\.evaluation\.rank")
    try:
        return module.run(args)
    except KeyboardInterrupt:
        module.announce("Interrupted. Repeat the command to reuse completed scores.")
        return 130
    except (Blocked, FileNotFoundError, ValueError) as exc:
        module.announce(f"BLOCKED | {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
