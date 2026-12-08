"""The v3 model matrix stays fail-closed until complete receipts are approved."""
from ..registry import process
from ..settings import Blocked
from ..spec import ROOT, digest, read, sha


def require_ready(spec):
    status = read(ROOT/"registry/v3/tasks.json")["models"][spec["id"]]
    if not spec["activation_checkpointing"] or not spec["amp"]:
        raise Blocked("Formal AC and AMP must be enabled")
    if status["status"] != "READY_FOR_USER_RUN" or status["spec_sha"] != digest(spec):
        raise Blocked(f"{spec['id']}: {status['status']}. {status.get('reason', '')}")
    if not spec["frozen"] and status.get("launch_policy") == "owner_approved_preflight":
        return
    directory = ROOT/".local"/"v3-readiness"
    proof = read(directory/f"{spec['id']}.json", {})
    current = process(ROOT, "rev-parse", "HEAD").stdout.strip()
    gates = {f"F{i:02}" for i in range(1, 17) if spec["frozen"] or i != 15}
    files = proof.get("receipts", {})
    if (proof.get("head") != current or proof.get("spec_sha") != digest(spec) or set(files) != gates
            or any(record.get("status") != "PASS" or not (directory/f"{spec['id']}-{gate}.json").is_file()
                   or sha(directory/f"{spec['id']}-{gate}.json") != record.get("sha256")
                   for gate, record in files.items())):
        raise Blocked("Complete proof for the current Formal v3 config, source and physical batch is required")
