"""Provenance locks and train/test path isolation around pinned data parsers."""
from collections import defaultdict
from pathlib import Path
import stat

from .settings import Blocked, research_lock
from .spec import PROTOCOLS, digest

def classes(dataset):
    from fastreid.data.datasets import DATASET_REGISTRY
    return DATASET_REGISTRY.get("CARGO" if dataset == "CARGO" else "LAGPeR")

def train_rows(dataset, root):
    cls = classes(dataset)
    folder = Path(root) / ("train" if dataset == "CARGO" else "bounding_box_train")
    parser = object.__new__(cls)
    rows = parser.process_dir(str(folder), is_train=True)
    if not rows:
        raise Blocked("Official train parser returned no images")
    return sorted(freeze_rows(rows, root, allowed=folder), key=lambda row: row[0])

def freeze_rows(rows, root, allowed=None):
    frozen = []
    paths = set()
    parents = {}
    for filename, pid, cam, view in rows:
        source = Path(filename)
        parent = source.parent
        if parent not in parents:
            parents[parent] = parent.resolve()
        path = parents[parent] / source.name
        try:
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                path = path.resolve()
                mode = path.stat().st_mode
        except OSError as exc:
            raise Blocked("Data parser returned an absent image") from exc
        if not stat.S_ISREG(mode) or not path.is_relative_to(root) or (allowed is not None and not path.is_relative_to(allowed)):
            raise Blocked("Data parser returned an absent image or escaped the allowed dataset split")
        relative = path.relative_to(root).as_posix()
        if relative in paths:
            raise Blocked("Duplicate path from official dataset parser")
        paths.add(relative)
        frozen.append([relative, pid, cam, view])
    return frozen

def train_manifest(spec, root, steps):
    rows = train_rows(spec["dataset"], root)
    if len(rows) // spec["batch"] != steps:
        raise Blocked("Actual train loader steps differ from the locked baseline")
    body = dict(dataset=spec["dataset"], split="official_train", rows=rows, steps_per_epoch=steps,
                images=len(rows), identities=len({row[1] for row in rows}))
    expected = research_lock()["datasets"][spec["dataset"]]
    if any(body[key] != expected[key] for key in ("images", "identities", "steps_per_epoch")) or (
        digest(rows) != expected["rows_sha256"]
    ):
        raise Blocked("Official train rows differ from the central research lock")
    return dict(body, sha256=digest(body))

def test_manifest(spec, root, train):
    from fastreid.data.datasets import DATASET_REGISTRY
    protocol_data = {}
    train_ids = {int(str(r[1]).rsplit("_", 1)[-1]) for r in train["rows"]}
    train_root = (root / ("train" if spec["dataset"] == "CARGO" else "bounding_box_train")).resolve()
    for protocol, class_name in PROTOCOLS[spec["dataset"]].items():
        data = DATASET_REGISTRY.get(class_name)(root=str(root.parent))
        query, gallery = freeze_rows(data.query, root), freeze_rows(data.gallery, root)
        if any((root / row[0]).is_relative_to(train_root) for row in query + gallery):
            raise Blocked("Official evaluation parser returned training paths")
        if train_ids & {int(row[1]) for row in query + gallery}:
            raise Blocked("Train and official test identities overlap")
        if {row[0] for row in query} & {row[0] for row in gallery}:
            raise Blocked("Official query/gallery path overlap")
        cams = defaultdict(set)
        for _, pid, cam, _ in gallery:
            cams[pid].add(cam)
        protocol_data[protocol] = dict(query=query, gallery=gallery,
                                      valid_queries=sum(bool(cams[pid] - {cam}) for _, pid, cam, _ in query))
    body = dict(dataset=spec["dataset"], split="official_test", protocols=protocol_data)
    return dict(body, sha256=digest(body))
