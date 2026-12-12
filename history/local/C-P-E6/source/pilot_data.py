"""The pinned upstream split, with a read-only cache for the E3 dataset."""

from collections import defaultdict, deque
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
import torch
import torchvision.transforms as T
from torchvision.transforms import functional as TF

from fastreid.data.common import CommDataset
from fastreid.data.data_utils import read_image
from fastreid.data.datasets import DATASET_REGISTRY
from fastreid.data.datasets.cargo_val import _parse, cargo_val_split
from fastreid.data.samplers import NaiveIdentitySampler


PROTOCOLS = dict(ALL='CARGO_VAL', AG='CARGO_VAL_AG', AA='CARGO_VAL_AA', GG='CARGO_VAL_GG')
DEPTH_SPEC = 'relative-inverse-depth-p02-p98-fp32-256x128-uint16-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as stream:
        stream.write(json_bytes(obj))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def valid_count(query, gallery):
    cameras = defaultdict(set)
    for _, pid, cam, _ in gallery:
        cameras[pid].add(cam)
    return sum(bool(cameras[pid] - {cam}) for _, pid, cam, _ in query)


def read_frozen_split(path, original):
    raw = path.read_bytes()
    if raw != original.read_bytes():
        raise RuntimeError('Pilot split differs from E3/E4')
    manifest = json.loads(raw)
    stored = manifest.pop('sha256')
    if hashlib.sha256(json_bytes(manifest)).hexdigest() != stored:
        raise RuntimeError('Frozen split checksum mismatch')
    manifest['sha256'] = stored
    groups = [manifest[name] for name in ('train', 'query', 'gallery')]
    if len({row[0] for rows in groups for row in rows}) != sum(map(len, groups)):
        raise RuntimeError('Overlapping image paths')
    if {row[1] for row in groups[0]} & {row[1] for rows in groups[1:] for row in rows}:
        raise RuntimeError('Overlapping training and validation identities')
    for rows in [*groups, *(m[k] for m in manifest['protocols'].values() for k in ('query', 'gallery'))]:
        if any(Path(row[0]).is_absolute() or not row[0].startswith('train/') or '..' in Path(row[0]).parts
               for row in rows):
            raise RuntimeError('Manifest contains an image outside CARGO/train')
    manifest['protocols'] = {name: manifest['protocols'][name] for name in PROTOCOLS}
    return manifest


def load_split(root, destination):
    train, query, gallery, val_ids = cargo_val_split(str(root / 'train'))
    train_ids = {_parse(p)[0] for p in train}
    assert len(train_ids) == 2250 and len(val_ids) == 250 and not train_ids.intersection(val_ids)
    assert not set(query).intersection(gallery) and len(set(train + query + gallery)) == 51451

    def record(path):
        file = Path(path)
        key = file.resolve().relative_to(root).as_posix()
        if not key.startswith('train/'):
            raise ValueError(f'Unexpected path outside CARGO train: {key}')
        return [key, *_parse(path)]

    manifest = dict(seed=0, val_ids=val_ids, train=list(map(record, train)),
                    query=list(map(record, query)), gallery=list(map(record, gallery)), protocols={})
    for title, name in PROTOCOLS.items():
        data_class = DATASET_REGISTRY.get(name)
        protocol = object.__new__(data_class)
        q = protocol._items(query, is_train=False, view=protocol.query_view)
        g = protocol._items(gallery, is_train=False, view=protocol.gallery_view)
        manifest['protocols'][title] = dict(
            query=[record(path) + [cam] for path, _, cam, _ in q],
            gallery=[record(path) + [cam] for path, _, cam, _ in g],
            valid_queries=valid_count(q, g), query_count=len(q), gallery_count=len(g))
    manifest['sha256'] = hashlib.sha256(json_bytes(manifest)).hexdigest()
    if destination.is_file():
        if json.loads(destination.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Committed split manifest differs from the pinned upstream split')
    else:
        write_json(destination, manifest)
    return manifest


def verify_depth(cache, cargo, manifest, memo):
    keys = sorted(row[0] for split in ('train', 'query', 'gallery') for row in manifest[split])
    marker = json.loads((cache / 'train.complete.json').read_text(encoding='utf-8'))
    revision = json.loads((cache / 'depth_revision.json').read_text(encoding='utf-8'))
    extraction = json.loads((cargo / 'EXTRACTION_COMPLETE.json').read_text(encoding='utf-8'))
    revision_id = revision['revision']
    if revision['model'] != 'depth-anything/Depth-Anything-V2-Small-hf':
        raise ValueError('Depth model differs from the required model')
    baseline = hashlib.sha256(json.dumps([revision_id, DEPTH_SPEC, extraction['content_sha256'], keys]).encode()).hexdigest()
    assert marker['identity'] == baseline and marker['spec'] == revision['spec'] == DEPTH_SPEC
    assert marker['revision'] == revision_id and marker['count'] == len(keys)
    db = cache / 'train.sqlite'
    assert sha(db) == marker['sha256'], 'Depth database hash mismatch'
    with sqlite3.connect(db.as_uri() + '?mode=ro', uri=True) as connection:
        present = {key for key, in connection.execute('SELECT key FROM depth WHERE length(data)=65536')}
    if set(keys) != present:
        raise RuntimeError('E3 depth database has missing or invalid training/validation entries')
    proof = revision | marker | {'hits': len(keys), 'misses': 0, 'scope': 'CARGO/train'}
    write_json(memo, proof)
    return proof


class ResumableIdentitySampler(NaiveIdentitySampler):
    """Replay only the upstream sampler indices, without loading old image batches."""

    consumed = 0

    def __iter__(self):
        stream = super().__iter__()
        if self.consumed:
            numpy = np.random.get_state()
            try:
                deque(islice(stream, self.consumed), maxlen=0)
            finally:
                np.random.set_state(numpy)
        yield from stream


class DepthDataset(CommDataset):
    def __init__(self, items, transform, cache, relabel):
        super().__init__(items, transform, relabel)
        self.database = cache / 'train.sqlite'
        self.connection = None

    def __getitem__(self, index):
        path, pid, cam, view = self.img_items[index]
        key = '/'.join(Path(path).parts[-3:])
        if not key.startswith('train/'):
            raise ValueError(f'Forbidden depth source: {key}')
        if self.connection is None:
            self.connection = sqlite3.connect(self.database.as_uri() + '?mode=ro', uri=True)
        row = self.connection.execute('SELECT data FROM depth WHERE key=?', (key,)).fetchone()
        if not row or len(row[0]) != 65536:
            raise ValueError(f'Missing/incompatible depth cache entry: {key}')
        values = torch.from_numpy(np.frombuffer(row[0], dtype='<u2').astype(np.float32).reshape(1, 256, 128))
        depth = torch.cat((values / 65535, torch.ones_like(values)))
        image, depth = paired_transform(read_image(path), depth, self.transform)
        if self.relabel:
            pid, cam = self.pid_dict[pid], self.cam_dict[cam]
        return dict(images=image, targets=pid, camids=cam, viewids=view, img_paths=path, depth=depth)

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def paired_transform(image, depth, transforms):
    for transform in transforms.transforms:
        if isinstance(transform, T.Resize):
            image = transform(image)
            assert image.size == (128, 256)
        elif isinstance(transform, T.Pad):
            image = transform(image)
            depth = TF.pad(depth, transform.padding, fill=0)
        elif isinstance(transform, T.RandomCrop):
            assert not transform.padding and not transform.pad_if_needed
            region = transform.get_params(image, transform.size)
            image, depth = TF.crop(image, *region), TF.crop(depth, *region)
        elif isinstance(transform, T.RandomHorizontalFlip):
            if torch.rand(1) < transform.p:
                image, depth = TF.hflip(image), TF.hflip(depth)
        elif isinstance(transform, T.RandomErasing):
            if torch.rand(1) < transform.p:
                value = transform.value
                if isinstance(value, (int, float)):
                    value = [float(value)]
                elif value == 'random':
                    value = None
                i, j, h, w, fill = transform.get_params(image, transform.scale, transform.ratio, value)
                if fill is not image:
                    image = TF.erase(image, i, j, h, w, fill, transform.inplace)
                    depth[:, i:i+h, j:j+w] = 0
        elif type(transform).__name__ == 'ToTensor':
            image = transform(image)
        else:
            raise ValueError(f'Unsupported synchronized transform: {transform!r}')
    return image, depth
