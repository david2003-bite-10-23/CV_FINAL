"""Publishable Git tree checks. Content approvals are checked separately."""
import re
from pathlib import Path
import subprocess

from .registry import process
from .settings import Blocked
from .spec import ROOT

BINARY = {".pth",".pt",".safetensors",".npz",".npy",".sqlite",".jpg",".jpeg",".png",".zip"}
PATTERN = re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{24,}|hf_[A-Za-z0-9]{25,}|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY-----)")
PRIVATE = re.compile(rb"[A-Za-z]:[\\/]+(?:Users|Project)[\\/]+[^\r\n:'\"> ]+", re.I)

def audit_staged(all_tracked=False):
    if all_tracked:
        raw = process(ROOT,"ls-files","-z").stdout
    else:
        raw = process(ROOT,"diff","--cached","--name-only","-z","--diff-filter=ACMR").stdout
    names = [name for name in raw.split("\0") if name]
    failures = []
    requests = "".join(f":{name}\n" for name in names).encode()
    batch = subprocess.run(["git","cat-file","--batch"],cwd=ROOT,input=requests,capture_output=True,check=True)
    cursor = 0
    for name in names:
        rel = Path(name)
        end = batch.stdout.index(b"\n", cursor)
        header = batch.stdout[cursor:end].split()
        cursor = end+1
        if header[-1]==b"missing":
            failures.append(f"{name} (unreadable index entry)")
            continue
        size = int(header[-1])
        blob = batch.stdout[cursor:cursor+size]
        cursor += size+1
        if (rel.suffix.lower() in BINARY or rel.name in {"local.yaml", ".env"} or ".local" in rel.parts
                or len(blob) > 8*1024*1024 or PATTERN.search(blob) or PRIVATE.search(blob)):
            failures.append(name)
    if failures:
        raise Blocked("Publication audit rejected: " + "; ".join(failures))
