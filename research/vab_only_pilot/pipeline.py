"""Foreground training and G02 evaluation for the approved candidate split."""
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader

from fastreid.data import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.data_utils import read_image
from fastreid.data.samplers import NaiveIdentitySampler
from fastreid.data.transforms import build_transforms
from fastreid.engine.hooks import LRScheduler
from fastreid.engine.train_loop import AMPTrainer
from fastreid.evaluation.rank import evaluate_rank
from fastreid.modeling import build_model
from fastreid.solver.build import build_lr_scheduler, build_optimizer
from fastreid.utils.compute_dist import build_dist
from fastreid.utils.env import RandomState, seed_all_rng
from fastreid.utils.events import EventStorage
from safetensors.torch import load_file

from model import VABOnly, old_g02
from sgps_ablation_storage import durable_json, units


STEPS = 181
EPOCHS = 20
TAG = "CANDIDATE_SPLIT_COMPARISON"


def log(folder, message):
    line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with (folder/"train.log").open("a", encoding="utf-8") as stream:
        stream.write(line+"\n")


def commit(folder, name, payload, sha):
    path = folder/name
    with NamedTemporaryFile(dir=folder, prefix=f".{name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        checksum = sha(temporary)
        # Seal content before selecting it on a subsequent run.
        temporary.replace(path)
        durable_json(path.with_suffix(".json"), dict(sha256=checksum, epoch=payload["epoch"]))
    finally:
        temporary.unlink(missing_ok=True)


def recover(folder, fingerprint, sha, read, say):
    # Milestones are also eligible recovery points after rolling corruption.
    candidates = sorted(folder.glob("*.pth"), key=lambda p: int(p.stem.rsplit("-",1)[-1].lstrip("E")),
                        reverse=True)
    for p in candidates:
        try:
            proof = read(p.with_suffix(".json"))
            if sha(p) != proof["sha256"]:
                raise ValueError("checksum mismatch")
            state = torch.load(p, map_location="cpu", weights_only=True)
            if state["fingerprint"] != fingerprint:
                raise ValueError("checkpoint fingerprint differs; start a different run ID")
            if state["step"] != state["epoch"] * STEPS or state["epoch"] != proof["epoch"]:
                raise ValueError("invalid committed epoch boundary")
            return state
        except (OSError, EOFError, KeyError, RuntimeError) as exc:
            say(f"Checkpoint {p.name} rejected: {exc}")
        except ValueError as exc:
            if "fingerprint" in str(exc):
                raise
            say(f"Checkpoint {p.name} rejected: {exc}")
    if candidates:
        raise ValueError("No verified checkpoint recovered; artifacts are preserved")
    return None


class Batches:
    """Keep the original sampler, collation and worker RNG on Windows."""
    def __init__(self, iterator, digest, device):
        self.iterator, self.digest, self.device = iterator, digest, device
        self.count = 0
        self.anchor = None
        self.order = None

    def __iter__(self):
        return self

    def __next__(self):
        batch = next(self.iterator)
        self.count += 1
        self.order = self.digest([self.order,batch["img_paths"]])
        if self.count % STEPS == 0:
            import hashlib
            pixels = hashlib.sha256(batch["images"].contiguous().numpy().tobytes()).hexdigest()
            self.anchor = self.digest([batch["img_paths"],pixels])
        return {k:v.to(self.device,non_blocking=True) if torch.is_tensor(v) else v for k,v in batch.items()}


def train(folder, cfg, root, manifest, fingerprint, sha, read, digest, resume, say):
    path = folder/"checkpoints"
    path.mkdir(exist_ok=True)
    final_weights = folder/"E020-model.pth"
    final_checksum = folder/"E020-model.json"
    if final_weights.exists() and final_checksum.exists():
        final = read(final_checksum)
        if final.get("fingerprint") not in (None,fingerprint):
            raise ValueError("Existing E020 model fingerprint differs")
        if final.get("fingerprint")==fingerprint and sha(final_weights)==final.get("sha256"):
            say("Verified E020 model is already available")
            return final_weights
        say("E020 export was not sealed; recovering from the verified training checkpoint")
    state = recover(path,fingerprint,sha,read,say)
    if state is None and final_weights.exists():
        raise ValueError("E020 export cannot be recovered without a verified training checkpoint")
    if state and not resume:
        raise ValueError("Existing training checkpoint requires --resume")
    seed_all_rng(cfg.SEED)
    torch.backends.cudnn.benchmark = cfg.CUDNN_BENCHMARK
    def train_row(row):
        file,pid,camera,view = row
        return str(root/file),f"cargo_{pid}",f"cargo_{camera-1}",view
    data = CommDataset([train_row(r) for r in manifest["train"]],build_transforms(cfg,is_train=True),relabel=True)
    sampler = NaiveIdentitySampler(data.img_items,cfg.SOLVER.IMS_PER_BATCH,cfg.DATALOADER.NUM_INSTANCE)
    if len(data)//cfg.SOLVER.IMS_PER_BATCH != STEPS:
        raise ValueError("Train cardinality does not yield 181 batches per epoch")
    if state and sampler._seed != state["sampler_seed"]:
        raise ValueError("Native sampler seed does not reproduce")
    loader = DataLoader(data,batch_sampler=BatchSampler(sampler,cfg.SOLVER.IMS_PER_BATCH,True),
                        num_workers=cfg.DATALOADER.NUM_WORKERS,collate_fn=fast_batch_collator,pin_memory=True)
    fresh = build_model(cfg)
    post_native = torch.get_rng_state()
    model = VABOnly(cfg,fresh).cuda()
    del fresh
    torch.set_rng_state(post_native)
    optimizer, wrapper = build_optimizer(cfg,model)
    groups = {}
    names = {id(p):name for name,p in model.named_parameters()}
    for group in wrapper.original():
        for p in group["params"]:
            groups[names[id(p)]] = dict(lr=group["lr"],weight_decay=group["weight_decay"])
    if any(groups[f"backbone.base.view_token_{view}"]["lr"] != .0016 for view in ("sky","ground")):
        raise ValueError("View Token optimizer groups differ from native PV4")
    durable_json(folder/"optimizer_groups.json",groups)
    rng = RandomState()
    start_epoch = state["epoch"] if state else 0
    loader_origin = state["loader_origin"] if state else rng.state_dict()
    rng.load_state_dict(loader_origin)
    say(f"Prepare native sampler | 8 workers | B256 | resume at E{start_epoch+1:03}")
    batches = Batches(iter(loader),digest,"cuda")
    if state and start_epoch < EPOCHS:
        for k in range(state["step"]):
            # Replay input workers through the original cursor, without any forward or optimizer update.
            next(batches)
            if (k+1) % STEPS == 0:
                say(f"Replay worker state {k+1}/{state['step']} batches")
        if (batches.anchor != state["augmentation_anchor"] or batches.order != state["sampler_order"]):
            raise ValueError("Replayed sample order or augmentation differs at committed epoch boundary")
    trainer = AMPTrainer(model,batches,optimizer,wrapper,grad_scaler=torch.amp.GradScaler("cuda"))
    scheduler = build_lr_scheduler(cfg,optimizer,STEPS)
    lr = LRScheduler(optimizer,scheduler)
    lr.trainer = trainer
    trainer.warmup_iters,trainer.delay_epochs = cfg.SOLVER.WARMUP_ITERS,cfg.SOLVER.DELAY_EPOCHS
    updates = 0
    if state:
        model.load_state_dict(state["model"],strict=True)
        optimizer.load_state_dict(state["optimizer"])
        for key, value in scheduler.items():
            value.load_state_dict(state["scheduler"][key])
        trainer.grad_scaler.load_state_dict(state["scaler"])
        rng.load_state_dict(state["rng"])
        updates = state["updates"]
        del state
    with EventStorage(start_epoch*STEPS) as storage:
        trainer.storage = storage
        trainer.iter = start_epoch*STEPS
        for ep in range(start_epoch,EPOCHS):
            trainer.epoch = ep
            now=last=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            totals={}
            for index in range(STEPS):
                storage.iter = trainer.iter
                lr.before_step()
                trainer.run_step()
                lr.after_step()
                updated = trainer.grad_scaler.get_scale() >= lr._scale
                updates += int(updated)
                values={k:float(storage.latest()[k][0]) for k in
                        ("loss_cls_id","loss_triplet_id","loss_cls_view","loss_oreg")}
                for k,v in values.items():
                    totals[k] = totals.get(k,0)+v
                trainer.iter += 1
                current=time.monotonic()
                if index==0 or index+1==STEPS or current-last>=10:
                    frac=(index+1)/STEPS
                    bar="#"*int(frac*16)+"-"*(16-int(frac*16))
                    eta=(current-now)*(1-frac)/frac
                    lrs=sorted(set(p["lr"] for p in optimizer.param_groups))
                    detail=" ".join(f"{k}={v:.4f}" for k,v in values.items())
                    say(f"E{ep+1:03}/020 [{bar}] {index+1}/{STEPS} | loss={sum(values.values()):.4f} "
                        f"{detail} | LR={lrs} | AMP={'update' if updated else 'skip'} "
                        f"| ETA {eta:.0f}s | VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
                    last=current
            lr.after_epoch()
            epoch=ep+1
            # Native eval built four CPU-RNG-consuming PyTorch iterators.
            # Keep those base-seed draws at E005/010/015 while deferring retrieval.
            if epoch in (5,10,15):
                for _ in cfg.DATASETS.TESTS:
                    torch.empty((),dtype=torch.int64).random_()
            report=dict(epoch=epoch,step=trainer.iter,successful_updates=updates,
                        mean_loss={k:v/STEPS for k,v in totals.items()},
                        seconds=time.monotonic()-now,peak_vram=int(torch.cuda.max_memory_allocated()))
            payload=dict(fingerprint=fingerprint,epoch=epoch,step=trainer.iter,updates=updates,
                         model=model.state_dict(),optimizer=optimizer.state_dict(),
                         scaler=trainer.grad_scaler.state_dict(),scheduler={k:v.state_dict() for k,v in scheduler.items()},
                         rng=rng.state_dict(),loader_origin=loader_origin,sampler_seed=sampler._seed,
                         augmentation_anchor=batches.anchor,sampler_order=batches.order,epoch_metrics=report)
            filename = f"E{epoch:03}.pth" if epoch%5==0 else f"rolling-{epoch:03}.pth"
            started=time.monotonic()
            commit(path,filename,payload,sha)
            report["checkpoint_seconds"]=time.monotonic()-started
            durable_json(folder/f"E{epoch:03}-training.json",report)
            durable_json(folder/"progress.json",dict(status="RUNNING",phase="train",split=TAG,
                         last_committed_epoch=epoch,total_epochs=EPOCHS,
                         step=trainer.iter,successful_updates=updates))
            for expired in sorted(path.glob("rolling-*.pth"))[:-2]:
                expired.unlink(missing_ok=True)
                expired.with_suffix(".json").unlink(missing_ok=True)
            say(f"Committed E{epoch:03} at optimizer-attempt {trainer.iter} | {filename}")
    commit(folder,"E020-model.pth",dict(epoch=20,model=model.state_dict()),sha)
    durable_json(final_checksum,dict(sha256=sha(final_weights),epoch=20,fingerprint=fingerprint))
    return final_weights


def evaluated(folder, mode, cfg, root, manifest, protocols, vector, weight_sha, fingerprint, sha, read, digest, say):
    rows = sorted(manifest["query"]+manifest["gallery"],key=lambda r:r[0])
    transform = build_transforms(cfg,is_train=False)
    binding = digest([fingerprint,mode,weight_sha,"raw-g02-fp32-cuda",str(transform),128])
    def compute(subset):
        cuda = torch.device("cuda")
        images = torch.stack([transform(read_image(str(root/p))) for p,*_ in subset]).to(cuda)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with torch.inference_mode():
            values = vector(dict(images=images,camids=torch.tensor([r[2]-1 for r in subset],device=cuda),
                                 viewids=[r[3] for r in subset])).float().cpu().numpy()
        return dict(values=values,pid=np.array([r[1] for r in subset]),camera=np.array([r[2] for r in subset]),
                    view=np.array([r[3] for r in subset]),model_seconds=np.asarray(time.monotonic()-start),
                    peak=np.array([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()]))
    row_metadata={r[0]:r[1:] for r in rows}
    def validate(arrays, keys):
        vec=arrays["values"]
        if arrays["image_key"].tolist()!=keys or vec.dtype!=np.float32 or vec.shape!=(len(keys),768) or (
                not np.isfinite(vec).all() or not (np.linalg.norm(vec,axis=1)>0).all()):
            raise ValueError("Invalid G02 shard")
        if [list(t) for t in zip(arrays["pid"].tolist(),arrays["camera"].tolist(),arrays["view"].tolist())] != [
                row_metadata[k] for k in keys]:
            raise ValueError("G02 shard metadata differs")
    arrays,artifact,timing=units(folder/"features"/mode,binding,rows,128,compute,validate,say)
    by_key={key:i for i,key in enumerate(arrays["image_key"].tolist())}
    metrics=[]
    for label,parts in manifest["protocols"].items():
        def split(items):
            return (torch.from_numpy(arrays["values"][[by_key[r[0]] for r in items]]),
                    np.array([r[1] for r in items]),np.array([r[4] for r in items]))
        target=folder/"metrics"/mode/f"{label}.json"
        target.parent.mkdir(parents=True,exist_ok=True)
        lock=digest([binding,artifact,label,parts])
        old=read(target) if target.is_file() else {}
        if (old.get("fingerprint")==lock and old.get("feature_sha")==artifact
                and [old.get(k) for k in ("n_query","n_gallery","n_valid_query")]==protocols[label]
                and all(isinstance(old.get(k),(int,float)) and 0<=old[k]<=100
                        for k in ("rank1_pct","map_pct"))):
            metrics.append(old)
            continue
        q,pid,camera=split(parts["query"])
        g,gpid,gcamera=split(parts["gallery"])
        cmc,ap,_=evaluate_rank(build_dist(q,g,"cosine"),pid,gpid,camera,gcamera,use_cython=False)
        if [len(q),len(g),len(ap)]!=protocols[label]:
            raise ValueError(f"{label} evaluated counts differ from manifest")
        row=dict(mode=mode,protocol=label,rank1_pct=float(cmc[0])*100,map_pct=float(np.mean(ap))*100,
                 n_query=len(q),n_gallery=len(g),n_valid_query=len(ap),fingerprint=lock,feature_sha=artifact)
        durable_json(target,row)
        say(f"{mode} {label} | R1 {row['rank1_pct']:.6f} | mAP {row['map_pct']:.6f}")
        metrics.append(row)
    return dict(metrics=metrics,timing=timing)


def run_pipeline(folder,cfg,root,manifest,protocols,weight,fingerprint,sha,read,digest,resume,phase):
    say=lambda message:log(folder,message)
    if not torch.cuda.is_available():
        raise ValueError("This pilot uses the original CUDA AMP configuration")
    state=folder/"progress.json"
    cfg_eval=cfg.clone()
    cfg_eval.defrost()
    cfg_eval.MODEL.BACKBONE.PRETRAIN=False
    cfg_eval.MODEL.BACKBONE.PRETRAIN_PATH=""
    cfg_eval.freeze()
    baseline=folder/"baseline.json"
    if phase in ("all","baseline"):
        durable_json(state,dict(status="RUNNING",phase="baseline",split=TAG))
        old=build_model(cfg_eval)
        old.load_state_dict(load_file(str(weight)),strict=True)
        old.eval().cuda()
        baseline_result=evaluated(folder,"PV4_20_G02",cfg_eval,root,manifest,protocols,
                                  lambda batch:old_g02(old,batch),sha(weight),fingerprint,sha,read,digest,say)
        durable_json(baseline,dict(fingerprint=fingerprint,**baseline_result))
        del old
        torch.cuda.empty_cache()
    if phase=="baseline":
        durable_json(state,dict(status="READY",phase="baseline_complete",split=TAG))
        return
    if not baseline.is_file() or read(baseline).get("fingerprint")!=fingerprint:
        raise ValueError("Finish the baseline phase against this candidate split before proceeding")
    if phase in ("all","train"):
        durable_json(state,dict(status="RUNNING",phase="train",split=TAG))
        final=train(folder,cfg,root,manifest,fingerprint,sha,read,digest,resume,say)
    else:
        final=folder/"E020-model.pth"
    if phase=="train":
        durable_json(state,dict(status="READY",phase="training_complete",split=TAG))
        return
    receipt=read(folder/"E020-model.json")
    if receipt["fingerprint"]!=fingerprint or receipt["sha256"]!=sha(final):
        raise ValueError("E020 artifact identity differs")
    durable_json(state,dict(status="RUNNING",phase="vab_evaluation",split=TAG))
    seed_all_rng(cfg.SEED)
    fresh=build_model(cfg_eval)
    model=VABOnly(cfg_eval,fresh)
    del fresh
    model.load_state_dict(torch.load(final,map_location="cpu",weights_only=True)["model"],strict=True)
    model.eval().cuda()
    compared=evaluated(folder,"VAB20_G02",cfg_eval,root,manifest,protocols,model,receipt["sha256"],
                       fingerprint,sha,read,digest,say)
    a=read(baseline)
    delta=[]
    for old in a["metrics"]:
        new=next(r for r in compared["metrics"] if r["protocol"]==old["protocol"])
        delta.append(dict(protocol=old["protocol"],rank1_pp=new["rank1_pct"]-old["rank1_pct"],
                          map_pp=new["map_pct"]-old["map_pct"]))
    durable_json(folder/"summary.json",dict(split=TAG,baseline=a,vab=compared,difference=delta))
    with (folder/"metrics.csv").open("w",encoding="utf-8",newline="") as stream:
        rows=a["metrics"]+compared["metrics"]
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines=["# PV4 E20 vs VAB Only E20","",TAG,
           "歷史 PV4 資料切分未能完整核實。兩組本次使用同一候選清單與 Plain cosine。","",
           "| 協議 | PV4 G02 R1 / mAP | VAB G02 R1 / mAP | Δ R1 / mAP (pp) |",
           "|---|---:|---:|---:|"]
    for d in delta:
        label=d["protocol"]
        arow=next(r for r in a["metrics"] if r["protocol"]==label)
        brow=next(r for r in compared["metrics"] if r["protocol"]==label)
        lines.append(f"| {label} | {arow['rank1_pct']:.6f} / {arow['map_pct']:.6f} | "
                     f"{brow['rank1_pct']:.6f} / {brow['map_pct']:.6f} | {d['rank1_pp']:+.6f} / {d['map_pp']:+.6f} |")
    (folder/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    durable_json(state,dict(status="COMPLETE",phase="report",split=TAG))
