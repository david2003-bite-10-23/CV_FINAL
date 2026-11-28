"""Generate private top-10 comparisons for a locked three-model dataset set."""
import argparse
import hashlib
from pathlib import Path
from random import Random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from visa_workspace.datasets import test_manifest
from visa_workspace.evaluation import distance
from visa_workspace.settings import Blocked
from visa_workspace.spec import ROOT, SPECS, put, read
import numpy as np
from PIL import Image, ImageDraw

def lookup(folder, lock):
    identity=read(folder/"evaluation_identity.json",{})
    if identity.get("checkpoint_sha")!=lock["weight_sha"] or identity.get("test_manifest_sha")!=lock["test_split_sha"]:
        raise Blocked("Feature cache has no matching evaluation identity")
    with np.load(folder/"features.npz",allow_pickle=False) as data:
        return dict(zip(data["paths"].tolist(),data["features"],strict=True))

def render(matches,root,destination):
    canvas=Image.new("RGB",(11*82,3*155),"white")
    draw=ImageDraw.Draw(canvas)
    for row,(label,query,gallery) in enumerate(matches):
        draw.text((1,row*155+2),label,fill="black")
        for col,(path,correct) in enumerate([(query,None),*gallery]):
            with Image.open(root/path) as source:
                tile=source.convert("RGB")
                tile.thumbnail((76,128))
            x,y=col*82,row*155+18
            canvas.paste(tile,(x+2,y+2))
            color="#087445" if correct else "#b1232a" if correct is not None else "#21496f"
            draw.rectangle((x,y,x+79,y+132),outline=color,width=2)
    canvas.save(destination)

def token(path, split):
    return hashlib.sha256((split+path).encode()).hexdigest()[:16]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",choices=("CARGO","LAGPeR"),required=True)
    ap.add_argument("--root",type=Path,required=True)
    for name in ("jx8","pv4","full"):
        ap.add_argument(f"--{name}",type=Path,required=True)
    args=ap.parse_args()
    dataset=args.dataset
    spec=SPECS["C-F-FULL" if dataset=="CARGO" else "L-F-FULL"]
    root=args.root.resolve()
    folders={name:getattr(args,name) for name in ("jx8","pv4","full")}
    expected={name: next(v["id"] for v in SPECS.values() if v["dataset"]==dataset and v["model_id"]==model)
              for name,model in zip(folders,("M01","M03","M06"),strict=True)}
    from visa_workspace.evaluation import checkpoint_proof
    locks={name:checkpoint_proof(path,SPECS[expected[name]],path.name)[1] for name,path in folders.items()}
    for name,lock in locks.items():
        identity=read(folders[name]/"evaluation_identity.json",{})
        lock["test_split_sha"]=identity.get("test_manifest_sha")
    if len({x["test_split_sha"] for x in locks.values()})!=1:
        raise Blocked("Comparison requires the identical locked test split")
    train=read(args.full/"train_manifest.json")
    manifest=test_manifest(spec,root,train)
    if manifest["sha256"]!=locks["full"]["test_split_sha"]:
        raise Blocked("Local dataset split differs")
    embeddings={name:lookup(path,locks[name]) for name,path in folders.items()}
    dest=ROOT/".local"/"retrieval_figures"/dataset
    dest.mkdir(parents=True,exist_ok=True)
    for protocol, rows in manifest["protocols"].items():
        q,g=rows["query"],rows["gallery"]
        distances={name:distance(np.stack([cache[r[0]] for r in q+g]),len(q),"plain")
                   for name,cache in embeddings.items()}
        all_query={}
        for i,(path,pid,cam,_) in enumerate(q):
            valid=[j for j,(_,person,camera,_) in enumerate(g) if person!=pid or camera!=cam]
            if not any(g[j][1]==pid for j in valid):
                continue
            matches=[]
            for name,d in distances.items():
                idx=np.argsort(d[i,valid])[:10]
                matches.append((name,path,[(g[valid[j]][0],g[valid[j]][1]==pid) for j in idx]))
            all_query[i]=matches
        rng=Random(0)
        figures=[]
        for success in (True,False):
            group=[i for i,rows in all_query.items() if rows[-1][-1][0][1]==success]
            for i in rng.sample(group,min(3,len(group))):
                matches=all_query[i]
                code=token(matches[-1][1],manifest["sha256"])
                outfile=dest/f"{protocol}_{code}.png"
                render(matches,root,outfile)
                figures.append(dict(file=outfile.name,protocol=protocol,query=code,full_rank1=success,
                                    rights="private dataset images", models={m:[dict(
                                    gallery=token(p,manifest["sha256"]),correct=correct,rank=k+1)
                                    for k,(p,correct) in enumerate(ranked)] for m,_,ranked in matches}))
        put(dest/f"{protocol}.manifest.json",dict(figures=figures,locks=locks))

if __name__=="__main__":
    try:
        main()
    except (Blocked, OSError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}",file=sys.stderr)
        raise SystemExit(2)
