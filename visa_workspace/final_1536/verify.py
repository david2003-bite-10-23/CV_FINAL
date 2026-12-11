"""Close only an E120 with complete training, public inference and canonical evidence."""
from ..benchmarking import import_measurement
from ..results import efficiency_valid, hf_valid, metrics_valid, training_valid, verified_remote
from ..spec import digest, put, read, sha
from ..workspace import locked_weight


def verify(spec,folder,local,registry,owner,row,finalize):
    from ..datasets import test_manifest
    from ..settings import Blocked, dataset_inputs
    from .gates import require_ready
    _,lock,train,_=locked_weight(spec,folder,row,local)
    if lock!=row.get("final_allowlist"):
        raise Blocked("Missing committed evaluation allowlist")
    root,_=dataset_inputs(spec,local)
    test=test_manifest(spec,root,train)
    official=read(folder/"plain.json",[])
    protocol_counts={k:(len(v["query"]),len(v["gallery"]),v["valid_queries"]) for k,v in test["protocols"].items()}
    raw_ok=metrics_valid(official,spec,lock,"plain") and lock["test_split_sha"]==test["sha256"] and all(
        (r["n_query"],r["n_gallery"],r["n_valid_query"])==protocol_counts[r["protocol"]] for r in official)
    weights=read(folder/"hf.json",{})
    repro=read(folder/"reproducibility.json",{})
    repro_rows=repro.get("metrics",{})
    vis=read(folder/"v3_private_visualization.json",{})
    receipt=read(folder/"visualization_receipt.json",{})
    import_measurement(spec,folder,lock)
    checks=dict(code_config=bool(require_ready(spec)) and lock["spec_sha"]==digest(spec),
        training=training_valid(spec,folder,lock,train),plain=raw_ok,diagnostics_applicable=raw_ok,
        visualization=(vis.get("checkpoint")==lock["weight_sha"] and vis.get("split_sha")==lock["test_split_sha"]
            and receipt.get("checkpoint")==lock["weight_sha"] and receipt.get("split_sha")==lock["test_split_sha"]
            and set(vis.get("protocols",{}))==set(spec["protocols"]) and all(
                (folder/"private/plain-retrieval"/p["file"]).is_file()
                for group in vis["protocols"].values() for p in group) and any(vis["protocols"].values())
            and all([sha(folder/"private/plain-retrieval"/p["file"]) for p in group]
                    ==receipt.get("protocols",{}).get(key,{}).get("image_sha256")
                    for key,group in vis["protocols"].items())),
        hf_weights=hf_valid(weights,lock),
        reproducibility=(repro.get("checkpoint_sha")==lock["weight_sha"] and repro.get("hf_sha")==weights.get("sha256")
            and repro.get("revision")==weights.get("revision") and repro.get("test_split_sha")==lock["test_split_sha"]
            and repro.get("evaluator_sha")==lock["evaluator_sha"] and repro.get("feature_dim")==1536
            and set(repro_rows)==set(spec["protocols"]) and raw_ok and all(
                abs(repro_rows[r["protocol"]][k]-r[k])<=.01 for r in official for k in ("rank1_pct","map_pct"))),
        efficiency_canonical=efficiency_valid(read(folder/"efficiency_canonical.json",{}),lock,canonical=True),
        synced=verified_remote(spec,lock,folder))
    checks["verified"]=all(checks.values())
    put(folder/"verification.json",dict(lock=lock,checks=checks))
    for name,present in checks.items():
        print(f"{name}: {'PASS' if present else 'PENDING'}")
    if finalize and checks["verified"]:
        registry.owned_update(spec["id"],owner,row["lease_id"],status="COMPLETED",phase="verified",
                              completion_checks=checks,current_epoch=120,lease_id=None)
    return 0 if checks["verified"] else 2
