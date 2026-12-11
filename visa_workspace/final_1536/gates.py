"""Require reviewed physical acceptance before any 1536D claim."""
from pathlib import Path
from hashlib import sha256

from ..settings import Blocked
from ..spec import ROOT, digest, read, sha


POLICY = Path("registry/concat1536/tasks.json")
REQUIRED = {"e0","inference","local_parity","gradient_paths","bn_ac_bank_parity","physical","resume","freeze"}


def source_fingerprint():
    paths = list((ROOT/"visa_workspace/final_1536").glob("*.py"))
    paths += list((ROOT/"visa_workspace/final_v3").glob("*.py"))
    paths += [ROOT/p for p in ("visa_workspace/spec.py","visa_workspace/train.py","visa_workspace/model.py",
        "visa_workspace/evaluation.py","visa_workspace/datasets.py","fastreid/modeling/heads/embedding_head.py",
        "fastreid/modeling/backbones/vision_transformer_multiview_ViSA.py","configs/CARGO/visa.yml","configs/LAGPeR/visa.yml",
        "registry/research_lock.json")]
    return digest({p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                   for p in paths})


def require_ready(spec):
    row=read(ROOT/POLICY)["models"][spec["id"]]
    if not spec["amp"] or not spec["activation_checkpointing"] or row["spec_sha"]!=digest(spec):
        raise Blocked("Formal 1536D spec, AMP or AC differs")
    if row["status"]!="READY_FOR_USER_RUN" or not row["can_claim"]:
        raise Blocked(f"{spec['id']}: {row['status']}. {row['reason']}")
    path=ROOT/"registry/concat1536/receipts"/f"{spec['id']}.json"
    if not path.is_file() or sha(path)!=row.get("receipt_sha256"):
        raise Blocked("Missing reviewed physical acceptance receipt")
    proof=read(path)
    if (proof.get("schema")!="concat1536-acceptance-v1" or proof.get("spec_sha")!=digest(spec)
            or proof.get("source_sha")!=source_fingerprint() or proof.get("batch")!=spec["batch"]
            or proof.get("status")!="PASS" or proof.get("updates",0)<5
            or proof.get("ac") is not True or proof.get("amp") is not True or proof.get("split")!="official_train"
            or any(proof.get("gates",{}).get(name)!="PASS" for name in REQUIRED)):
        raise Blocked("Physical evidence does not match the released code/spec and all required gates")
    return row
