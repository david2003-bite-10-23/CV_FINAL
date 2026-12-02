"""Load or construct split-scoped frozen Depth Anything caches for DMGF V2."""
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
from threading import local as thread_local

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from fastreid.data.common import CommDataset
from fastreid.data.data_utils import read_image
from fastreid.data.transforms.transforms import ToTensor
from .settings import Blocked, local_settings
from .spec import ROOT, digest, put, read, sha

REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
SCHEMA = "depth-anything-v2-small-relative-raw-fp32-mask-aware-256x128-v1"
SIZE = (256, 128)
BYTES = 256 * 128 * 4


def resize(depth, mask, size):
    clean = torch.where(mask & torch.isfinite(depth), depth, 0)
    denom = F.interpolate((mask & torch.isfinite(depth)).float(), size, mode="bilinear", align_corners=False)
    numer = F.interpolate(clean, size, mode="bilinear", align_corners=False)
    valid = denom >= 1 - 1e-6
    return torch.where(valid, numer / denom.clamp_min(1e-6), 0), valid


@torch.inference_mode()
def depth_batch(images, processor, teacher, device):
    from transformers.image_processing_utils import BatchFeature

    # The pinned processor preserves aspect ratio. Batch only tensors with
    # identical shapes so no extra resampling or padding enters the teacher.
    pixels = processor(images=images, return_tensors=None)["pixel_values"]
    groups = defaultdict(list)
    for i, image in enumerate(pixels):
        groups[image.shape].append(i)
    encoded = np.empty((len(images), 1, *SIZE), dtype="<f4")
    for indices in groups.values():
        inputs = BatchFeature({"pixel_values": [pixels[i] for i in indices]}, tensor_type="pt").to(device)
        raw = teacher(**inputs).predicted_depth[:, None].float()
        values, valid = resize(raw, torch.isfinite(raw), SIZE)
        encoded[indices] = torch.where(valid, values, torch.nan).cpu().numpy()
    return encoded


def paired_transform(image, depth, mask, transforms):
    padding = torch.zeros_like(mask)
    erased = None
    for transform in transforms.transforms:
        if isinstance(transform, T.Resize):
            image = transform(image)
            size = (image.height, image.width)
            if depth.shape[-2:] != size:
                depth, mask = [x[0] for x in resize(depth[None], mask[None], size)]
                padding = torch.zeros_like(mask)
        elif isinstance(transform, T.Pad):
            image = transform(image)
            depth = TF.pad(depth, transform.padding, fill=0)
            mask = TF.pad(mask, transform.padding, fill=1)
            padding = TF.pad(padding, transform.padding, fill=1)
        elif isinstance(transform, T.RandomCrop):
            if transform.padding is not None or transform.pad_if_needed:
                raise ValueError("Unexpected implicit crop padding")
            area = transform.get_params(image, transform.size)
            image, depth, mask, padding = (TF.crop(x, *area) for x in (image, depth, mask, padding))
        elif isinstance(transform, T.RandomHorizontalFlip):
            if torch.rand(1) < transform.p:
                image, depth, mask, padding = (TF.hflip(x) for x in (image, depth, mask, padding))
        elif isinstance(transform, T.RandomErasing):
            if torch.rand(1) < transform.p:
                value = transform.value
                if isinstance(value, (float, int)):
                    value = [float(value)]
                elif isinstance(value, str):
                    value = None
                elif isinstance(value, tuple):
                    value = list(value)
                i, j, h, w, patch = transform.get_params(image, transform.scale, transform.ratio, value)
                if patch is not image:
                    image = TF.erase(image, i, j, h, w, patch, transform.inplace)
                    erased = torch.zeros_like(mask)
                    erased[:, i:i+h, j:j+w] = True
        elif isinstance(transform, (T.ToTensor, ToTensor)):
            image = transform(image)
        else:
            raise ValueError(f"Unreviewed RGB/depth transform: {type(transform).__name__}")
    if image.shape[-2:] != tuple(depth.shape[-2:]) or depth.shape != mask.shape:
        raise ValueError("Aligned RGB and depth dimensions diverged")
    if erased is None:
        erased = torch.zeros_like(mask)
    before = mask & ~padding & depth.isfinite()
    final = before & ~erased
    return image, depth, torch.cat((mask,padding,before,final,erased))



ASSETS = {
    "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
    "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
    "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
}


def open_cache(db):
    return sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)


def cache_keys(conn):
    return {key for key, size in conn.execute("SELECT key,length(data) FROM depth")
            if size == BYTES}


def prepare_cache(dataset, root, split, manifest_sha, files, config=None, notify=None):
    """Materialize raw teacher depth in a split-bound cache under the GPU writer."""
    config = local_settings() if config is None else config
    config = config.get("dmgf", {})
    expected = set(files)
    if split not in ("official_train", "official_test") or not expected:
        raise Blocked("DMGF needs a nonempty official split manifest")
    train_dir = "train" if dataset == "CARGO" else "bounding_box_train"
    for key in expected:
        path = Path(key)
        if (path.is_absolute() or ".." in path.parts or not path.parts
                or (path.parts[0] == train_dir) != (split == "official_train")):
            raise Blocked("DMGF input path violates the official split")
    custom = config.get("cache_root")
    cache_root = Path(custom).expanduser() if custom else ROOT/".local"/"dmgf-depth"
    proof = dict(schema=SCHEMA, revision=REVISION, source_files=ASSETS, dataset=dataset,
                 split=split, manifest_sha=manifest_sha, rows_sha=digest(sorted(expected)))
    folder = cache_root.resolve()/dataset/split/digest(proof)
    db = folder/"depth.sqlite"
    if dataset == "CARGO" and split == "official_train" and config.get("cargo_pilot_cache"):
        source = Path(config["cargo_pilot_cache"]).expanduser().resolve()
        saved = read(source/"depth_cache_manifest.json", {})
        image_id = read(root/"EXTRACTION_COMPLETE.json", {}).get("content_sha256")
        pilot_db = source/"train.sqlite"
        if (saved.get("scope") == "CARGO/train" and saved.get("schema") == SCHEMA
                and saved.get("source_files") == ASSETS and saved.get("revision") == REVISION
                and image_id and saved.get("cargo_content_sha") == image_id and pilot_db.is_file()
                and saved.get("sha256") == sha(pilot_db)):
            with closing(open_cache(pilot_db)) as conn:
                if cache_keys(conn) == expected:
                    return pilot_db, saved["sha256"]

    complete = read(folder/"manifest.json")
    if complete is not None:
        if not db.is_file() or complete != dict(proof, sha256=sha(db)):
            raise Blocked("DMGF cache verification failed")
        return db, complete["sha256"]
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS depth (key TEXT PRIMARY KEY, data BLOB NOT NULL)")
        existing = cache_keys(conn)
        if not existing <= expected:
            raise Blocked("DMGF cache contains out-of-split keys")
        todo = sorted(expected - existing)
        if todo:
            assets_path = config.get("teacher_snapshot")
            if not assets_path:
                raise Blocked("Configure dmgf.teacher_snapshot with the local pinned Depth Anything V2 Small files")
            snapshot = Path(assets_path).expanduser().resolve()
            if any(not (snapshot/name).is_file() or sha(snapshot/name) != checksum
                   for name, checksum in ASSETS.items()):
                raise Blocked("Local Depth Anything files differ from the P04 Pilot revision")
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True, use_fast=False)
            teacher = AutoModelForDepthEstimation.from_pretrained(snapshot, local_files_only=True)
            teacher = teacher.eval().requires_grad_(False).cuda()
            for start in range(0, len(todo), 8):
                keys = todo[start:start+8]
                images = []
                for key in keys:
                    path = (root/key).resolve()
                    if not path.is_relative_to(root) or path.is_relative_to(root/train_dir) != (split == "official_train"):
                        raise Blocked("DMGF image resolves outside the allowed split")
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                encoded = depth_batch(images, processor, teacher, "cuda")
                conn.executemany("INSERT OR REPLACE INTO depth VALUES (?, ?)",
                                 [(key, value.tobytes()) for key, value in zip(keys, encoded, strict=True)])
                conn.commit()
                if notify and (start % 128 == 0 or start+len(keys) == len(todo)):
                    notify(f"DMGF {split} depth cache {len(existing)+start+len(keys):,}/{len(expected):,}")
            del teacher
            torch.cuda.empty_cache()
        if cache_keys(conn) != expected:
            raise Blocked("DMGF depth cache is incomplete")
    complete = dict(proof, sha256=sha(db))
    put(folder/"manifest.json", complete)
    return db, complete["sha256"]


class DepthDataset(CommDataset):
    def __init__(self, items, transform, db, root, relabel):
        super().__init__(items, transform, relabel)
        self.db, self.root = db, root
        self.thread = thread_local()

    def __getstate__(self):
        return {key: value for key, value in self.__dict__.items() if key != "thread"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.thread = thread_local()

    def __getitem__(self, index):
        path, pid, cam, view = self.img_items[index]
        key = Path(path).relative_to(self.root).as_posix()
        if not hasattr(self.thread, "connection"):
            self.thread.connection = open_cache(self.db)
        row = self.thread.connection.execute("SELECT data FROM depth WHERE key=?", (key,)).fetchone()
        if row is None or len(row[0]) != BYTES:
            raise Blocked(f"Invalid DMGF depth record: {key}")
        depth = torch.from_numpy(np.frombuffer(row[0], dtype="<f4").copy()).reshape(1, *SIZE)
        rgb, depth, valid = paired_transform(read_image(path), depth, torch.isfinite(depth), self.transform)
        if self.relabel:
            pid, cam = self.pid_dict[pid], self.cam_dict[cam]
        return dict(images=rgb, targets=pid, camids=cam, viewids=view, img_paths=path,
                    pilot_depth=depth, pilot_mask=valid)
