"""
Prediction and evaluation shared by train.py, tools/explain.py and tools/make_tables.py.

Probabilities are stored as uint8 at 352 x 352 (probs.npz); every metric is computed from these stored maps after
bilinear resizing to the original GT size, so ensembles / controls computed later from probs.npz use exactly the
same path as the single models.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from data import normalise
from losses import structure_loss
from utils.metrics import image_metrics


@torch.no_grad()
def predict(model, loader, device, size, amp=True, extra=False, tta=False, raw=False):
    """-> dict(ids, probs uint8 (N,S,S), gts list of bool arrays, loss mean, [gate, pL, pG uint8]).
    tta: average the probabilities of the image and its horizontal / vertical flips (flipped back).
    raw: also return float32 probabilities ('pf') for ensembling before rounding."""
    model.eval()
    ids, probs, gts, losses, pf = [], [], [], [], []
    ex = {'gate': [], 'pL': [], 'pG': []}
    for x, y, m, i in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp and device == 'cuda'):
            out = model(normalise(x))
        logit = F.interpolate(out['out'].float(), size=(size, size), mode='bilinear', align_corners=False)
        losses.append(float(structure_loss(logit, y)) * x.shape[0])
        p = torch.sigmoid(logit)
        if tta:
            for dims in ((3,), (2,)):
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp and device == 'cuda'):
                    o = model(normalise(torch.flip(x, dims)))['out']
                o = F.interpolate(o.float(), size=(size, size), mode='bilinear', align_corners=False)
                p = p + torch.sigmoid(torch.flip(o, dims))
            p = p / 3
        if raw:
            pf.append(p[:, 0].cpu().numpy().astype(np.float32))
        probs.append((p[:, 0] * 255).round().byte().cpu().numpy())
        if extra and out.get('gate') is not None:
            ex['gate'].append(_u8(out['gate'], size))
            ex['pL'].append(_u8(torch.sigmoid(out['branch'][0].float()), size))
            ex['pG'].append(_u8(torch.sigmoid(out['branch'][1].float()), size))
        ids += i
        gts += m
    res = dict(ids=ids, probs=np.concatenate(probs), gts=gts, loss=sum(losses) / max(1, len(ids)))
    if raw:
        res['pf'] = np.concatenate(pf)
    for k, v in ex.items():
        if v:
            res[k] = np.concatenate(v)
    return res


def _u8(t, size):
    t = F.interpolate(t.float(), size=(size, size), mode='bilinear', align_corners=False)
    return (t[:, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()


def to_gt_size(prob_u8, shape):
    p = prob_u8.astype(np.float32) / 255.0
    return cv2.resize(p, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _job(a):
    prob_u8, gt, full = a
    return image_metrics(to_gt_size(prob_u8, gt.shape), gt, full)


def evaluate(probs, gts, pool=None, full=True):
    args = [(p, g, full) for p, g in zip(probs, gts)]
    if pool is None:
        return [_job(a) for a in args]
    return list(pool.map(_job, args, chunksize=8))


def summarise(rows, keys):
    return {k: float(np.mean([r[k] for r in rows])) for k in keys if rows and k in rows[0]} | {'n': len(rows)}
