"""Archive the existing native ETGM captures and regenerate public tables on CPU."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
from pathlib import Path
import json
import platform
import re
import shutil

import numpy as np

HERE=Path(__file__).resolve().parents[1]
GROUPS=("shared","aerial","ground")
LABELS={"C-R0":"CARGO JX8","C02":"CARGO PV8 (exploratory)","L-R0":"LAGPeR JX8"}
IDS={"C-R0":"1926b2de2e9155dd","C02":"55d163688a2bd359","L-R0":"afac6727b816-8976ab9ceeb7"}
SHAS={"C-R0":"79ed8d316757aa1e1cca3f21cd7b920d0001ffb6e11b18d685bc9a1176af39d0",
      "C02":"33826c685321391d6c8b998d25c986d2d8c45f169fb11f9cea3536972ac275ce",
      "L-R0":"afac6727b8162cb24641d5507dfc4a99e91b1d74ef82b55d6247e304740b79ce"}
PRIVATE=re.compile(r"(?i)(?:[A-Z]:[\\/]+(?:Users|Documents|Data)\b|/(?:home|Users)/|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def canonical(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def write_csv(directory,name,rows):
    path=directory/f"{name}.csv"
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        out=csv.DictWriter(stream,fields,lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def public_copy(source,dest,*,redact=False):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if source.suffix.lower() in (".png",".svg"):
        shutil.copyfile(source,dest)
        return
    raw=source.read_bytes()
    text=raw.decode("utf-8-sig")
    if PRIVATE.search(text):
        if not redact:
            raise ValueError(f"Private path or token in {source.name}")
        # A log may include a user profile path. Do not discard the rest of the event.
        text=re.sub(r'(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s\x22]+',"<USERPROFILE>",text)
        if PRIVATE.search(text):
            raise ValueError(f"Unsafe log cannot be published: {source.name}")
        dest.write_text(text.replace("\r\n","\n"),encoding="utf-8",newline="\n")
    else:
        dest.write_bytes(raw)


def expected(rows,group,start=0,end=None):
    return np.array([i for i in range(start,len(rows) if end is None else end)
                     if group=="shared" or rows[i][3].lower()==group],dtype=int)


def curves(indices,weights,order):
    ranking=np.argsort(order)
    n=len(indices)
    results=[]
    for m in range(1,9):
        take=ranking[indices]<m
        slots=int(take.sum())
        pairs=int(take.all(1).sum())
        mass=float((weights*take).sum()/n)
        assert max(0,slots-n)<=pairs<=slots/2
        assert not results or slots>=results[-1]["kept_slots"] and pairs>=results[-1]["kept_pairs"]
        results.append(dict(m=m,kept_ids=" ".join(map(str,order[:m])),kept_slots=slots,kept_pairs=pairs,
            n_images=n,slot_coverage=slots/(2*n),pair_coverage=pairs/n,weight_coverage=mass))
    assert results[0]["kept_pairs"]==0 and results[-1]["kept_slots"]==2*n and results[-1]["kept_pairs"]==n
    assert abs(results[-1]["weight_coverage"]-1)<1e-9
    return results


def minimum(rows,slot=90,pair=0,weight=0):
    return next(r for r in rows if r["m"]>=2 and 100*r["kept_slots"]>=slot*2*r["n_images"]
                and 100*r["kept_pairs"]>=pair*r["n_images"] and 100*r["weight_coverage"]+1e-10>=weight)


def verify_native(data,want):
    row,idx,weights,logits=(data[k] for k in ("row","ids","weights","logits"))
    assert np.array_equal(row,want) and idx.shape==(len(row),2) and weights.shape==idx.shape
    assert logits.shape==(len(row),8) and np.isfinite(logits).all()
    assert np.all((idx>=0)&(idx<8)) and np.all(idx[:,0]!=idx[:,1])
    assert np.isfinite(weights).all() and np.all(weights>=0) and np.allclose(weights.sum(1),1,rtol=0,atol=2e-6)
    raw=np.take_along_axis(logits,idx,axis=1).astype("f8")
    assert np.array_equal(raw,np.sort(logits,axis=1)[:,-2:][:,::-1])
    mix=np.exp(raw-raw[:,:1])
    mix/=mix.sum(1,keepdims=True)
    error=float(np.max(np.abs(mix-weights)))
    assert error<=2e-6
    return error,int(np.sum(np.abs(raw[:,0]-raw[:,1])<=1e-6))


def inputs(workspace,cid):
    local=workspace/".local"
    if cid=="L-R0":
        result=local/"etgm_usage/LAGPeR/L-R0"/IDS[cid]
        recorded=read(result/"run_manifest.json")
        rows=read(result/"private_rows.json")
        assert canonical(rows)==recorded["split_sha"]
        audit=read(result/"audit.json")
        folder=local/"runs/L-R0/0bb3efb8470e4f3893131ef146e3a339"
        weight=folder/"E120.pth"
        summary=read(result/"summary.json")
        chunks={g:{name:[] for name in ("row","ids","weights","logits")} for g in GROUPS}
        for start in range(0,len(rows),recorded["shard"]):
            end=min(len(rows),start+recorded["shard"])
            path=result/"cache"/f"{start:06}.npz"
            marker=read(path.with_suffix(".json"))
            assert marker["sha"]==file_sha(path) and marker["start"]==start and marker["end"]==end
            assert IDS[cid].endswith(marker["key"][:12])
            with np.load(path,allow_pickle=False) as f:
                for group,cols in chunks.items():
                    for name,values in cols.items():
                        values.append(f[f"{group}_{name}"])
        matrices={g:{k:np.concatenate(v) for k,v in cols.items()} for g,cols in chunks.items()}
        original={g:summary[g]["sections"] for g in GROUPS}
    else:
        result=local/"cargo-clustering/top2-rank-weight"/IDS[cid]
        recorded=read(result/"manifest.json")
        evidence=read(result/"evidence.json")
        full=local/"cargo-clustering/full"/recorded["cache_run"]
        rows=read(full/"image_rows.json")
        assert canonical(rows)==evidence["rows_sha"]
        audit=read(result/"audit.json")
        folder=local/"cargo-clustering/weights"/cid
        weight=folder/"model.safetensors"
        cache=result/"features"/cid if cid=="C-R0" else full/cid/"features"
        matrices={}
        for group in GROUPS:
            path=cache/f"{group}.npy"
            assert file_sha(path)==evidence["files"][group]
            matrices[group]=np.load(path,mmap_mode="r",allow_pickle=False)
        original={g:{s:read(result/g/"summary.json")["sections"][f"{s}/all"]
                     for s in ("fit","held","full")} for g in GROUPS}
    assert recorded["status"].startswith("DONE")
    assert file_sha(weight)==SHAS[cid]
    assert audit.get("checkpoint_sha",audit.get("weight_sha"))==SHAS[cid]
    assert not ({x[1] for x in rows if x[4]=="fit"} & {x[1] for x in rows if x[4]=="held"})
    assert len(rows)==len({x[0] for x in rows})
    return result,recorded,audit,folder,rows,matrices,original


def collect(workspace,dest):
    data=dest/"data"
    data.mkdir(parents=True,exist_ok=True)
    names=("manifest_summary","expert_counts","rank_weights","rank_histogram","pairs",
           "coverage_curves","capacity_decisions","threshold_sensitivity")
    export={name:[] for name in names}
    index={}
    for cid in IDS:
        result,manifest,audit,folder,rows,matrices,sections=inputs(workspace,cid)
        dataset="LAGPeR" if cid=="L-R0" else "CARGO"
        index[cid]=dict(checkpoint_sha256=SHAS[cid],checkpoint_bytes_hash_verified=True,source_run=IDS[cid],
            status=manifest["status"],training_commit=audit.get("source_commit",audit.get("training_commit")),
            capture_manifest=manifest,capture_audit=audit,raw_policy="private per project rules",
            raw_cache_sha=({x.name:read(x)["sha"] for x in sorted((result/"cache").glob("[0-9]*.json"))}
                           if cid=="L-R0" else read(result/"evidence.json")["files"]),
            native_audit={},archive_source_shas={})
        for file in sorted(result.iterdir()):
            if file.name in ("private_rows.json","report_bundle.zip","run.log") or file.suffix not in (".csv",".json",".md"):
                continue
            target=dest/"reports"/cid/file.name
            public_copy(file,target)
            index[cid]["archive_source_shas"][file.name]=file_sha(file)
        index[cid]["private_original_figures"]={file.name:file_sha(file)
                        for file in sorted((result/"figures").glob("*.png"))}
        if (result/"run.log").is_file():
            public_copy(result/"run.log",dest/"reports"/cid/"run.log",redact=True)
        for name in ("resolved.yaml","optimizer_groups.json","hf.json"):
            public_copy(folder/name,dest/"configs"/cid/name)
        public_copy(workspace/"diagnostics"/("lagper_usage/l-r0-e120.yaml" if cid=="L-R0" else
                    f"cargo_clustering/top2_weights/{cid.lower()}.yaml"),dest/"configs"/cid/"profile.yaml")
        all_curves={}
        for group in GROUPS:
            v=matrices[group]
            want=expected(rows,group)
            error,ties=verify_native(v,want)
            index[cid]["native_audit"][group]=dict(selected_softmax_max_abs=error,near_logit_ties=ties,rows=len(want))
            meta=[rows[i] for i in want]
            parts=np.array([r[4] for r in meta])
            pids=np.array([r[1] for r in meta])
            ids=v["ids"].astype(int)
            w=v["weights"].astype(float)
            w/=w.sum(1,keepdims=True)
            masks=dict(fit=parts=="fit",held=parts=="held",full=parts!="")
            orders={s:np.argsort(-np.bincount(ids[m].ravel(),minlength=8),kind="stable") for s,m in masks.items()}
            all_curves[group]={}
            for split,mask in masks.items():
                d=sections[group][split]
                pre=dict(dataset=dataset,checkpoint_id=cid,split=split,group=group,n_images=int(mask.sum()),
                         n_pid=len(set(pids[mask])))
                idx,ww=ids[mask],w[mask]
                assert (d["n"],d["pids"])==(pre["n_images"],pre["n_pid"])
                export["manifest_summary"].append(pre|dict(native_k=2,experts=8,status=manifest["status"]))
                for e in d["experts"]:
                    i=e["expert"]
                    n1,n2=(int((idx[:,r]==i).sum()) for r in range(2))
                    mass=float(ww[idx==i].sum())
                    assert (n1,n2)==(e["first_count"],e["second_count"]) and abs(mass/len(idx)-e["global_weight_share"])<1e-6
                    export["expert_counts"].append(pre|dict(expert_id=i,first_count=n1,second_count=n2,
                       hit_count=n1+n2,slot_share=(n1+n2)/(2*len(idx)),weight_sum=mass,weight_share=mass/len(idx)))
                for rank in (1,2):
                    m=d["stats"][f"top{rank}"]
                    ci=d["ci"][f"top{rank}"]["ci95"]
                    assert abs(ww[:,rank-1].mean()-m["mean"])<1e-6
                    export["rank_weights"].append(pre|dict(rank=rank,mean=m["mean"],median=m["p50"],p05=m["p5"],
                      p95=m["p95"],std=m["std"],ci_lo=ci[0],ci_hi=ci[1],per_image_effective_mix=d["stats"]["effective_mix"]["mean"]))
                export["rank_histogram"].extend(pre|dict(lower=b["low"],upper=b["high"],count=b["count"],share=b["fraction"])
                                                     for b in d["bins"])
                for kind,pairs in (("ordered",d["pairs"]),("unordered",d["unordered"])):
                    for x in pairs:
                        export["pairs"].append(pre|dict(kind=kind,first_expert=x.get("first",x.get("a")),
                            second_expert=x.get("second",x.get("b")),count=x["count"],
                            mean_w1=x["rank1"]["mean"] if kind=="ordered" else None,
                            mean_w2=x["rank2"]["mean"] if kind=="ordered" else None))
                ranking=split
                sources=("held","fit") if split=="held" else (split,)
                for ranking in sources:
                    c=curves(idx,ww,orders[ranking])
                    tag=f"{ranking}/{split}"
                    all_curves[group][tag]=c
                    export["coverage_curves"].extend(pre|dict(rank_source_split=ranking,eval_split=split,**v) for v in c)
            for rule,pair_min in (("R1",0),("R2",85)):
                c=all_curves[group]
                fit=minimum(c["fit/fit"],pair=pair_min)
                held=c["fit/held"][fit["m"]-1]
                held_min=minimum(c["fit/held"],pair=pair_min)
                descriptive=minimum(c["held/held"],pair=pair_min)
                success=(100*held["kept_slots"]>=90*2*held["n_images"] and
                         100*held["kept_pairs"]>=pair_min*held["n_images"])
                export["capacity_decisions"].append(dict(dataset=dataset,checkpoint_id=cid,rule_id=rule,
                    group=group,fit_m=fit["m"],fit_slot=fit["slot_coverage"],fit_pair=fit["pair_coverage"],
                    held_slot=held["slot_coverage"],held_pair=held["pair_coverage"],held_weight=held["weight_coverage"],
                    held_descriptive_m=descriptive["m"],fit_rank_held_min_m=held_min["m"],
                    min_held_slot=held_min["slot_coverage"],min_held_pair=held_min["pair_coverage"],min_held_weight=held_min["weight_coverage"],
                    validation_status="PASS" if success else "CAPACITY_SENSITIVE",warning=(audit.get("interpretation") or manifest["status"])))
        for slot,pair,weight in ((80,0,0),(90,0,0),(90,85,0),(95,0,0),(99,0,0),(0,90,0),(0,95,0),(0,99,0),
                                 (0,0,90),(0,0,95),(0,0,99)):
            for key in ("fit/fit","fit/held","held/held","full/full"):
                m=[minimum(all_curves[g][key],slot,pair,weight)["m"] for g in GROUPS]
                export["threshold_sensitivity"].append(dict(dataset=dataset,checkpoint_id=cid,split=key,
                    rule_id=("R1" if (slot,pair,weight)==(90,0,0) else "R2" if (slot,pair,weight)==(90,85,0) else "sensitivity"),
                    slot_threshold=slot/100,pair_threshold=pair/100,weight_threshold=weight/100,
                    shared_e=m[0],aerial_e=m[1],ground_e=m[2],total_e=sum(m)))
    v41=workspace/".local/cargo-clustering/capacity-v41-c02-full/806f7e7d0ddab458"
    for file in sorted(v41.glob("*")):
        if file.suffix in (".md",".csv",".json"):
            public_copy(file,dest/"reports/C02-v4.1"/file.name)
    index["C02"]["private_v41_original_figures"]={file.name:file_sha(file)
                    for file in sorted((v41/"figures").glob("*.png"))}
    for g in GROUPS:
        path=v41/"C02"/g/"original_router.json"
        public_copy(path,dest/"reports/C02-v4.1"/g/path.name)
    (data/"source_index.json").write_text(json.dumps(dict(python=platform.python_version(),
        numpy=np.__version__,checkpoints=index),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    for name,rows in export.items():
        write_csv(data,name,rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,help="Private workspace containing the original results and caches")
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    if args.workspace:
        collect(args.workspace.resolve(),args.out.resolve())
    from render_archive import render
    render(args.out.resolve())


if __name__=="__main__":
    main()
