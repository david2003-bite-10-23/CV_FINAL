"""Exercise real two-client GitHub CAS on a fresh isolated acceptance branch."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visa_workspace.registry import Registry, target
from visa_workspace.settings import Blocked, local_settings
from visa_workspace.spec import ROOT, put


def main():
    runtime = local_settings()
    url, owner = target(runtime)
    if not runtime.get("publication_approved"):
        raise Blocked("The target must be approved before writing a remote acceptance branch")
    branch = f"refs/heads/acceptance/cas-{uuid4().hex}"
    registry = Registry(url, branch=branch)
    registry.initialize()
    key = "C-F-E6"

    def claim(_):
        try:
            return Registry(url, branch=branch).claim(key, owner)
        except Blocked as exc:
            if "already RUNNING" not in str(exc):
                raise
            return None

    with ThreadPoolExecutor(max_workers=2) as clients:
        winners = [row for row in clients.map(claim, range(2)) if row is not None]
    if len(winners) != 1:
        raise Blocked("CAS race did not return one confirmed lease")
    revision, states = registry.snapshot()
    if states[key]["lease_id"] != winners[0]["lease_id"]:
        raise Blocked("Accepted lease differs from remote GitHub branch")
    put(ROOT/".local/acceptance-github-cas.json",
        dict(status="passed", branch=branch, commit=revision, winners=1, formal_registry_touched=False))
    print(f"One lease won on {branch} at {revision}")


if __name__ == "__main__":
    try:
        main()
    except (Blocked, OSError, ValueError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        raise SystemExit(2)
