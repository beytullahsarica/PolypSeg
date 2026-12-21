"""
Datasets for the standard polyp protocol.

Train / val come from TrainDataset via splits/folds_v2.json (val = fold k, train = the other folds); the five test
sets are never part of a fold. Everything is read through datasets_prepared/manifest.csv (written by
tools/prepare_data.py). Images are resized to size x size (352, the field standard); the val / test loaders also
return the ORIGINAL binary mask: all metrics are computed at the original resolution.

Images leave the dataset as float in [0, 1] (not normalised): the Fourier appearance augmentation runs on
the GPU before normalisation (see utils/freq_aug.py); normalise() is applied in the train / eval loops.
"""
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

TEST_SETS = ['Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300']
SEEN_SETS = ['Kvasir', 'CVC-ClinicDB']
UNSEEN_SETS = ['CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300']
SHORT = {'Kvasir': 'Kvasir', 'CVC-ClinicDB': 'ClinicDB', 'CVC-ColonDB': 'ColonDB', 'ETIS-LaribPolypDB': 'ETIS',
         'CVC-300': 'CVC-300'}
SOURCE_ID = {'Kvasir': 0, 'ClinicDB': 1}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalise(x):
    return (x - MEAN.to(x.device, x.dtype)) / STD.to(x.device, x.dtype)


def read_manifest(root):
    path = os.path.join(root, 'datasets_prepared', 'manifest.csv')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{path} missing: see README.md')
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['img'] = os.path.join(root, r['img']) if not os.path.isabs(r['img']) else r['img']
        r['mask'] = os.path.join(root, r['mask']) if not os.path.isabs(r['mask']) else r['mask']
        r['area_frac'] = float(r['area_frac'])
    return rows


def fold_split(root, folds_file, fold):
    """-> (train rows, val rows). Fails loudly on any mismatch."""
    rows = read_manifest(root)
    path = folds_file if os.path.isabs(folds_file) else os.path.join(root, folds_file)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'fold file {path} missing')
    with open(path) as f:
        spec = json.load(f)
    k = int(spec['k'])
    if not 0 <= fold < k:
        raise ValueError(f'fold {fold} not in 0..{k - 1}')
    val_ids = set(spec['folds'][str(fold)])
    all_ids = set(sum(spec['folds'].values(), []))
    train_rows = [r for r in rows if r['role'] == 'train']
    man_ids = {r['id'] for r in train_rows}
    if man_ids != all_ids:
        raise ValueError(f'fold file and manifest disagree: {len(man_ids ^ all_ids)} ids differ')
    tr = [r for r in train_rows if r['id'] not in val_ids]
    va = [r for r in train_rows if r['id'] in val_ids]
    if any(int(r['fold']) != fold for r in va):
        raise ValueError('manifest fold column disagrees with the fold file')
    groups_tr = {r['group'] for r in tr}
    leak = [r['id'] for r in va if r['group'] in groups_tr]
    if leak:
        raise ValueError(f'{len(leak)} val images share a group with train images, e.g. {leak[:3]}')
    print(f'[SPLIT] {path} ({spec.get("version")}) fold {fold}/{k}: train {len(tr)} '
          f'(Kvasir {sum(r["source"] == "Kvasir" for r in tr)}, ClinicDB {sum(r["source"] == "ClinicDB" for r in tr)}), '
          f'val {len(va)} (Kvasir {sum(r["source"] == "Kvasir" for r in va)}, '
          f'ClinicDB {sum(r["source"] == "ClinicDB" for r in va)})')
    return tr, va


def test_rows(root, sets=None, unique_only=False):
    rows = [r for r in read_manifest(root) if r['role'] == 'test']
    sets = sets or TEST_SETS
    out = {s: [r for r in rows if r['set'] == s] for s in sets}
    if unique_only:
        with open(os.path.join(root, 'datasets_prepared', 'test_unique.json')) as f:
            keep = json.load(f)['unique']
        out = {s: [r for r in v if r['id'] in set(keep[s])] for s, v in out.items()}
    return out


def _load_pair(r, size):
    im = Image.open(r['img']).convert('RGB')
    m = Image.open(r['mask']).convert('L')
    a = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    b = (np.asarray(m.resize((size, size), Image.NEAREST)) > 127).astype(np.uint8) * 255
    return a, b


def build_augment(level='std'):
    if level == 'none':
        return None
    ops = [v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
           v2.RandomApply([v2.RandomAffine(degrees=20, translate=(0.10, 0.10), scale=(0.75, 1.25))], p=0.7)]
    if level == 'std':                         # mild colour jitter for every model (fair baseline)
        ops.append(v2.RandomApply([v2.ColorJitter(0.2, 0.2, 0.1, 0.02)], p=0.5))
    elif level == 'strong':                    # control for Fourier mixing: replaces the mild jitter
        ops.append(v2.RandomApply([v2.ColorJitter(0.5, 0.5, 0.5, 0.1)], p=0.8))
    return v2.Compose(ops)


class TrainSet(Dataset):
    """Preloads all images resized to size (uint8, ~0.5 GB for 1,450 images at 352)."""

    def __init__(self, rows, size=352, augment='std', limit=0):
        self.rows = rows[:limit] if limit else rows
        self.size = size
        with ThreadPoolExecutor(8) as ex:
            pairs = list(ex.map(lambda r: _load_pair(r, size), self.rows))
        self.imgs = np.stack([p[0] for p in pairs])
        self.masks = np.stack([p[1] for p in pairs])
        self.src = np.array([SOURCE_ID[r['source']] for r in self.rows], dtype=np.int64)
        self.tf = build_augment(augment)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = tv_tensors.Image(torch.from_numpy(self.imgs[i]).permute(2, 0, 1).contiguous())
        msk = tv_tensors.Mask(torch.from_numpy(self.masks[i])[None])
        if self.tf is not None:
            img, msk = self.tf(img, msk)
        x = img.as_subclass(torch.Tensor).float() / 255.0
        y = (msk.as_subclass(torch.Tensor) > 127).float()
        return x, y, int(self.src[i]), i


class EvalSet(Dataset):
    """Val / test: image at size x size, mask at size (for the val loss) and the original mask (for metrics)."""

    def __init__(self, rows, size=352, limit=0):
        self.rows = rows[:limit] if limit else rows
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(r['img']).convert('RGB')
        m = np.asarray(Image.open(r['mask']).convert('L')) > 127
        x = torch.from_numpy(np.array(im.resize((self.size, self.size), Image.BILINEAR), dtype=np.uint8))
        x = x.permute(2, 0, 1).float() / 255.0
        y = Image.fromarray(m.astype(np.uint8) * 255).resize((self.size, self.size), Image.NEAREST)
        y = torch.from_numpy(np.array(y) > 127).float()[None]
        return x, y, m, r['id']


def eval_collate(batch):
    xs, ys, ms, ids = zip(*batch)
    return torch.stack(xs), torch.stack(ys), list(ms), list(ids)
