"""Read-only E6 soft cache and augmentation synchronized with the pinned RGB pipeline."""

import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import torch
from torch.nn import functional as F
import torchvision.transforms as T
from torchvision.transforms import functional as TF

from fastreid.data.common import CommDataset
from fastreid.data.data_utils import read_image
from fastreid.data.datasets.cargo_val import _parse
from pilot_data import sha

NUM_CLASSES = 8
LABELS = ['background', 'head', 'torso', 'arms', 'legs', 'feet', 'accessory', 'unknown']
SCHEMA = 'cargo-human-part-pixel-f16le-zlib-v1'


class ParserBlocked(RuntimeError):
    pass


def open_cache(target, project, manifest):
    selection, complete = target / 'parser_manifest.json', target / 'cache_manifest.json'
    if not selection.is_file() or not complete.is_file():
        raise ParserBlocked('E6 needs a selected, train-audited parser and complete soft probability cache')
    parser = json.loads(selection.read_text(encoding='utf-8'))
    info = json.loads(complete.read_text(encoding='utf-8'))
    if parser.get('status') != 'selected' or parser.get('schema') != SCHEMA or parser.get('labels') != LABELS:
        raise ParserBlocked('E6 parser quality review has not selected a matching parser')
    if (info['status'] != 'complete' or info['parser_hash'] != sha(selection)
            or info['split_hash'] != manifest['sha256']):
        raise ParserBlocked('E6 cache and parser/split manifests differ')
    folder = (project / 'data/human_part_cache').resolve()
    database = (project / info['relative_path']).resolve()
    if database.parent != folder or not database.is_file() or sha(database) != info['sha256']:
        raise ParserBlocked('E6 cache path/hash verification failed')
    expected = {r[0] for split in ('train','query','gallery') for r in manifest[split]}
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as handle:
        actual = {r[0] for r in handle.execute('SELECT path FROM parts')}
    if actual != expected or info['count'] != len(expected):
        raise ParserBlocked('E6 cache coverage differs from the frozen CARGO manifest')
    return database, info


def decode_parts(payload, height, width, valid, key):
    if valid not in (0,1) or height <= 0 or width <= 0:
        raise RuntimeError(f'Invalid E6 cache shape or validity {key}')
    array = np.frombuffer(zlib.decompress(payload), dtype='<f2').astype(np.float32).reshape(NUM_CLASSES,height,width)
    if (not np.isfinite(array).all() or array.min() < 0 or array.max() > 1
            or np.abs(array.sum(axis=0)-1).max() > .003):
        raise RuntimeError(f'Invalid E6 cached probabilities {key}')
    return array


def paired_parts(image, probability, transforms):
    for step in transforms.transforms:
        if isinstance(step, T.Resize):
            image = step(image)
            probability = F.interpolate(probability[None], size=(image.height, image.width),
                                        mode='bilinear', align_corners=False)[0]
        elif isinstance(step, T.Pad):
            image = step(image)
            probability = TF.pad(probability, step.padding, fill=0)
            probability[0] = torch.where(probability.sum(0).eq(0), 1., probability[0])
        elif isinstance(step, T.RandomCrop):
            assert not step.padding and not step.pad_if_needed
            params = step.get_params(image, step.size)
            image, probability = TF.crop(image, *params), TF.crop(probability, *params)
        elif isinstance(step, T.RandomHorizontalFlip):
            if torch.rand(1) < step.p:
                image, probability = TF.hflip(image), TF.hflip(probability)
        elif isinstance(step, T.RandomErasing):
            if torch.rand(1) < step.p:
                value = step.value
                if isinstance(value, (int,float)):
                    value = [float(value)]
                elif value == 'random':
                    value = None
                i, j, h, w, fill = step.get_params(image, step.scale, step.ratio, value)
                if fill is not image:
                    image = TF.erase(image, i, j, h, w, fill, step.inplace)
                    probability[:, i:i+h, j:j+w] = 0
                    probability[-1, i:i+h, j:j+w] = 1
        elif type(step).__name__ == 'ToTensor':
            image = step(image)
        else:
            raise ValueError(f'Unsupported E6 paired transform {step!r}')
    probability /= probability.sum(0, keepdim=True).clamp_min(1e-8)
    if image.shape != (3,256,128) or probability.shape != (NUM_CLASSES,256,128):
        raise RuntimeError('E6 RGB and parsing coordinates do not match the pinned input')
    patches = F.avg_pool2d(probability, 16, stride=12).flatten(1).transpose(0,1).contiguous()
    return image, patches


class ParsingDataset(CommDataset):
    def __init__(self, items, transforms, database, relabel):
        super().__init__(items, transforms, relabel)
        self.database = database
        self.connection = None
        self.checked = {}

    def __getitem__(self, index):
        path, pid, cam, view = self.img_items[index]
        image_path = Path(path)
        key = '/'.join(image_path.parts[-3:])
        if not key.startswith('train/'):
            raise RuntimeError(f'Forbidden E6 input {key}')
        if self.connection is None:
            self.connection = sqlite3.connect(self.database.as_uri() + '?mode=ro', uri=True)
        row = self.connection.execute('SELECT image_sha,height,width,payload,valid FROM parts WHERE path=?', (key,)).fetchone()
        if row is None:
            raise RuntimeError(f'Missing E6 cache entry {key}')
        digest, height, width, payload, valid = row
        stamp = image_path.stat()
        signature = (stamp.st_size, stamp.st_mtime_ns)
        if self.checked.get(key) != signature:
            if sha(image_path) != digest:
                raise RuntimeError(f'Image fingerprint differs from E6 cache {key}')
            self.checked[key] = signature
        image = read_image(path)
        if image.size != (width,height):
            raise RuntimeError(f'E6 parser geometry/flag mismatch {key}')
        array = decode_parts(payload, height, width, valid, key)
        image, parts = paired_parts(image, torch.from_numpy(array), self.transform)
        if self.relabel:
            pid, cam = self.pid_dict[pid], self.cam_dict[cam]
        return dict(images=image, targets=pid, camids=cam, viewids=view, img_paths=path,
                    part_probs=parts, parser_valid=valid, part_camera=_parse(path)[1])

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
