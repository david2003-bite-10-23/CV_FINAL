"""Durable per-unit artifacts for the isolated SGPS ablation."""
from contextlib import contextmanager, suppress
import hashlib
import json
import os
from pathlib import Path
import socket
from tempfile import NamedTemporaryFile
import time
from zipfile import BadZipFile

import numpy as np

from analyze_sgps_e120 import read
from report import atomic_text, jsonable
from visa_workspace.spec import digest


@contextmanager
def writer(root, log):
    lock = root / "writer.lock"
    with lock.open("a+b") as handle:
        if lock.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            acquire = lambda: msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire()
        except OSError as exc:
            raise ValueError(f"Run already has a writer or its lock is inaccessible: {lock}") from exc
        provenance = root / "writer.json"
        if provenance.exists() and read(provenance).get("active"):
            log("Recovered stale writer metadata after acquiring the OS lock.")
        owner = dict(active=True, pid=os.getpid(), host=socket.gethostname())
        durable_json(provenance, owner)
        try:
            yield
        finally:
            durable_json(provenance, dict(owner, active=False))


def durable_json(path, payload):
    with atomic_text(path, encoding="utf-8") as stream:
        json.dump(jsonable(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def checksum(arrays):
    h = hashlib.sha256()
    for name, a in sorted(arrays.items()):
        h.update(json.dumps([name, a.dtype.str, a.shape]).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def save_shard(path, payload, meta):
    payload = dict(payload, metadata=np.asarray(json.dumps(meta, sort_keys=True)))
    proof = checksum(payload)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
            np.savez_compressed(f, **payload, checksum=np.asarray(proof))
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(9):
            try:
                os.replace(temp, path)
                return proof
            except PermissionError as exc:
                if getattr(exc,"winerror",None) not in (5,32,33) or attempt==8:
                    raise
                time.sleep(min(.05*2**attempt,1.))
    finally:
        if temp is not None:
            with suppress(OSError):
                temp.unlink(missing_ok=True)


def load_shard(path, meta):
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    proof = str(arrays.pop("checksum"))
    if checksum(arrays)!=proof or json.loads(str(arrays.pop("metadata")))!=meta:
        raise ValueError("Shard checksum or fingerprint mismatch")
    return arrays, proof


def units(root, fingerprint, rows, batch_size, execute, validate, log):
    root.mkdir(parents=True, exist_ok=True)
    ledger = []
    chunks = []
    start = last = time.monotonic()
    skipped = 0
    for i in range(0,len(rows),batch_size):
        subset=rows[i:i+batch_size]
        keys=[r[0] for r in subset]
        meta=dict(fingerprint=fingerprint,start=i,stop=i+len(keys))
        path=root/f"{i:05d}.npz"
        if path.exists():
            try:
                arrays, proof=load_shard(path,meta)
                validate(arrays,keys)
                skipped+=1
            except (OSError,ValueError,KeyError,EOFError,BadZipFile) as exc:
                log(f"{root.name} | recomputing invalid shard {path.name}: {exc}")
                arrays=None
        else:
            arrays=None
        if arrays is None:
            arrays=execute(subset)
            arrays["image_key"]=np.asarray(keys)
            validate(arrays,keys)
            proof=save_shard(path,arrays,meta)
        feature_proof=checksum({k:v for k,v in arrays.items() if k not in ("model_seconds","peak")})
        ledger.append(dict(proof=proof, features=feature_proof, model_seconds=float(arrays["model_seconds"]),
                           peak=arrays["peak"].tolist()))
        chunks.append(arrays)
        now=time.monotonic()
        if i==0 or now-last>=15 or meta["stop"]==len(rows):
            done=meta["stop"]
            elapsed=now-start
            eta=(len(rows)-done)*elapsed/done
            peak=max(x["peak"][1] for x in ledger)/2**30
            log(f"{root.name} | batch {i//batch_size+1} | {done:,}/{len(rows):,} ({done/len(rows):.1%}) "
                f"| {elapsed:.0f}s | stage ETA {eta:.0f}s | total ETA N/A | resumed {skipped} | peak reserved {peak:.2f} GiB")
            last=now
    merged={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0] if k not in ("model_seconds","peak")}
    timing=dict(model_seconds=sum(x["model_seconds"] for x in ledger),
                peak_allocated=max(x["peak"][0] for x in ledger),
                peak_reserved=max(x["peak"][1] for x in ledger),
                images=len(rows),resumed_shards=skipped)
    artifact=digest([x["features"] for x in ledger])
    durable_json(root/"complete.json",dict(fingerprint=fingerprint,feature_artifact=artifact,
                                         shard_checksums=[x["proof"] for x in ledger],timing=timing))
    return merged,artifact,timing
