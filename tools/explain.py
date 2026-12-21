"""
Explainability for the trained polyp models (GPU).

Methods (target = sum of the polyp LOGITS over the predicted polyp region, Seg-Grad-CAM style):
  gradcampp   Grad-CAM++ (Chattopadhay et al. 2018)
  hirescam    HiResCAM (Draelos & Carin 2020) = Seg-HiRes-Grad-CAM for segmentation (Rheude et al. 2024): provably
              shows the locations the layer used, recommended over Grad-CAM for medical images
  gradcam     Grad-CAM (Selvaraju et al. 2017), for reference
  occlusion   grey patch (32 px, stride 16) sliding over the image, drop of the target score; model-agnostic, so it is
              the one used to COMPARE architectures (CAMs depend on the chosen layer)
CAM layers: each model's last decoder feature map (model.cam_layers()).

Faithfulness (deletion test): the top-k % pixels of a map (k = 5, 10, 20, 40) are replaced by a blurred copy of the
image; the drop of the mean polyp probability on the predicted region is measured and compared with a random map.
Larger drop than random = the map points at evidence the model really uses.
Attribution: share of map energy inside the GT polyp, inside a 10 px band around the GT boundary and outside.

For UGF the gate map and both branch probabilities are saved too: they show which branch decided each pixel.

Outputs (results/xai/ by default), every panel its own PNG, combined figures built from those panels:
  panels/<image>/<exp>_<what>.png
  fig_xai_<image>_combined.png / .pdf     rows = models, cols = image | GT | prediction | maps
  xai_per_image.csv, xai_summary.csv      faithfulness + attribution per model x method
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import SHORT, UNSEEN_SETS, normalise, test_rows  # noqa: E402
from models import get_model  # noqa: E402
from train import load_ckpt  # noqa: E402
from utils import paper_style as ps  # noqa: E402

KS = (0.05, 0.10, 0.20, 0.40)


class Wrap(nn.Module):
    """Model -> (B, 1, S, S) logit, as pytorch-grad-cam expects a tensor."""

    def __init__(self, m, size):
        super().__init__()
        self.m, self.size = m, size
        self.last = None

    def forward(self, x):
        out = self.m(normalise(x))
        self.last = out
        return F.interpolate(out['out'].float(), size=(self.size, self.size), mode='bilinear', align_corners=False)


class RegionTarget:
    def __init__(self, mask):
        self.mask = mask

    def __call__(self, out):                    # out: (1, S, S) for one sample
        return (out[0] * self.mask).sum()


def load_run(exp, device):
    d = os.path.join(ROOT, 'results', exp)
    with open(os.path.join(d, 'config.json')) as f:
        cfg = json.load(f)
    m = get_model(cfg['model'], cfg.get('model_opts', '')).to(device).eval()
    load_ckpt(m, os.path.join(d, 'best_model.pth'))
    return m, cfg


def pick_images(ref_exp, per_set=3):
    """Same images for every model: per unseen set the best / median / worst Dice of the reference run, plus the
    median image of each seen set."""
    path = os.path.join(ROOT, 'results', ref_exp, 'test_per_image.csv')
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r['set'] != 'val']
    out = []
    for s in ['Kvasir', 'CVC-ClinicDB'] + UNSEEN_SETS:
        rs = sorted([r for r in rows if r['set'] == s], key=lambda r: float(r['dice']))
        if not rs:
            continue
        qs = (0.5,) if s not in UNSEEN_SETS else ((1.0, 0.5, 0.0) if per_set == 3 else
                                                   tuple(np.linspace(1, 0, per_set)))
        for q in qs:
            r = rs[int(round(q * (len(rs) - 1)))]
            if r['id'] not in out:
                out.append(r['id'])
    return out


def load_image(row, size):
    from PIL import Image
    im = Image.open(row['img']).convert('RGB')
    gt = np.asarray(Image.open(row['mask']).convert('L')) > 127
    x = np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.uint8)
    g = cv2.resize(gt.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
    return x, g


@torch.no_grad()
def occlusion_map(wrap, x, region, patch=32, stride=16, bs=32):
    S = x.shape[-1]
    base = (wrap(x)[0, 0] * region).sum().item()
    pos = [(i, j) for i in range(0, S - patch + 1, stride) for j in range(0, S - patch + 1, stride)]
    heat = torch.zeros(S, S, device=x.device)
    cnt = torch.zeros(S, S, device=x.device)
    for b in range(0, len(pos), bs):
        chunk = pos[b:b + bs]
        xs = x.repeat(len(chunk), 1, 1, 1)
        for k, (i, j) in enumerate(chunk):
            xs[k, :, i:i + patch, j:j + patch] = 0.5
        sc = (wrap(xs)[:, 0] * region).sum(dim=(1, 2))
        for k, (i, j) in enumerate(chunk):
            heat[i:i + patch, j:j + patch] += max(0.0, base - sc[k].item())
            cnt[i:i + patch, j:j + patch] += 1
    h = (heat / cnt.clamp(min=1)).cpu().numpy()
    return h / h.max() if h.max() > 0 else h


@torch.no_grad()
def deletion(wrap, x, region, cam, rng):
    """Mean polyp probability on the region after replacing the top-k % pixels of cam by a blurred image."""
    xb = torch.from_numpy(cv2.GaussianBlur(x[0].permute(1, 2, 0).cpu().numpy(), (31, 31), 0)).permute(2, 0, 1)[None]
    xb = xb.to(x.device)
    base = torch.sigmoid(wrap(x))[0, 0][region.bool()].mean().item()
    out = {'base': base}
    flat = cam.ravel()
    order = np.argsort(-flat)
    rnd = rng.permutation(flat.size)
    S = cam.shape[0]
    for k in KS:
        n = int(k * flat.size)
        for name, idx in (('map', order[:n]), ('rand', rnd[:n])):
            m = np.zeros(flat.size, dtype=np.float32)
            m[idx] = 1
            mt = torch.from_numpy(m.reshape(S, S)).to(x.device)[None, None]
            xd = x * (1 - mt) + xb * mt
            out[f'{name}_{k}'] = torch.sigmoid(wrap(xd))[0, 0][region.bool()].mean().item()
    return out


def attribution(cam, gt, band=10):
    e = cam / max(cam.sum(), 1e-8)
    dil = cv2.dilate(gt.astype(np.uint8), np.ones((2 * band + 1,) * 2, np.uint8)).astype(bool)
    ero = cv2.erode(gt.astype(np.uint8), np.ones((2 * band + 1,) * 2, np.uint8)).astype(bool)
    bnd = dil & ~ero
    return dict(share_gt=float(e[gt].sum()), share_boundary=float(e[bnd].sum()), share_outside=float(e[~dil].sum()),
                ratio_gt=float(e[gt].sum() / max(gt.mean(), 1e-8)))


def heat_overlay(img, h, alpha=0.5):
    import matplotlib
    c = matplotlib.colormaps['viridis'](np.clip(h, 0, 1))[..., :3]
    return np.clip((1 - alpha) * img / 255.0 + alpha * c, 0, 1)


def error_overlay(img, pred, gt):
    o = img.astype(np.float32) / 255.0
    for m, col in ((pred & gt, ps.TP), (pred & ~gt, ps.FP), (~pred & gt, ps.FN)):
        o[m] = 0.4 * o[m] + 0.6 * np.array(col)
    return o


def save_png(arr, path):
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.dtype != np.uint8 else arr
    if a.ndim == 2:
        a = cv2.applyColorMap(a, cv2.COLORMAP_VIRIDIS)[..., ::-1]
    cv2.imwrite(path, np.ascontiguousarray(a[..., ::-1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiments', nargs='+', required=True, help='results/<exp> runs to explain (one fold)')
    p.add_argument('--ref', default='', help='run whose per-image Dice picks the images (default: first)')
    p.add_argument('--ids', nargs='*', default=None, help='explicit test ids, e.g. CVC-ColonDB/12')
    p.add_argument('--methods', nargs='+', default=['gradcampp', 'hirescam', 'occlusion'])
    p.add_argument('--out', default='results/xai')
    p.add_argument('--size', type=int, default=352)
    p.add_argument('--labels', nargs='*', default=None, help='display names, same order as --experiments')
    p.add_argument('--per_set', type=int, default=3,
                   help='images per unseen set for the metrics (evenly spaced Dice quantiles of --ref, fixed rule); '
                        'figures are made only for the 3-per-set images (best / median / worst)')
    a = p.parse_args()
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, HiResCAM
    CAMS = {'gradcam': GradCAM, 'gradcampp': GradCAMPlusPlus, 'hirescam': HiResCAM}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    rows_by_id = {r['id']: r for v in test_rows(ROOT).values() for r in v}
    ref = a.ref or a.experiments[0]
    if a.ids:
        ids, fig_ids = list(a.ids), set(a.ids)
    else:
        fig_list = pick_images(ref, 3)
        fig_ids = set(fig_list)
        ids = fig_list + [i for i in pick_images(ref, a.per_set) if i not in fig_ids]
    labels = a.labels or a.experiments
    print(f'[XAI] {len(ids)} images ({len(fig_ids)} with figures): {ids}')
    rng = np.random.RandomState(0)
    per_image, grid = [], {i: [] for i in ids if i in fig_ids}
    for exp, lab in zip(a.experiments, labels):
        model, cfg = load_run(exp, device)
        wrap = Wrap(model, a.size).eval()
        for iid in ids:
            img, gt = load_image(rows_by_id[iid], a.size)
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].to(device) / 255.0
            with torch.no_grad():
                logit = wrap(x)[0, 0]
            prob = torch.sigmoid(logit).cpu().numpy()
            pred = prob >= 0.5
            region = torch.from_numpy(pred if pred.any() else gt).float().to(device)
            fig = iid in fig_ids                              # panel files / combined figure only for these
            pdir = os.path.join(out, 'panels', iid.replace('/', '_'))
            tag = exp.replace('/', '_')
            ov = error_overlay(img, pred, gt)
            cells = [('pred', ov)]
            if fig:
                os.makedirs(pdir, exist_ok=True)
                save_png(img, os.path.join(pdir, 'image.png'))
                save_png(ps.overlay(img, gt, ps.POLYP, 0.5), os.path.join(pdir, 'gt.png'))
                save_png(ov, os.path.join(pdir, f'{tag}_pred.png'))
            if fig and wrap.last.get('gate') is not None:     # UGF: gate and branch maps
                g = F.interpolate(wrap.last['gate'].float(), size=(a.size,) * 2, mode='bilinear')[0, 0].detach().cpu().numpy()
                bl = [torch.sigmoid(F.interpolate(b.float(), size=(a.size,) * 2, mode='bilinear'))[0, 0].detach().cpu().numpy()
                      for b in wrap.last['branch']]
                for nm, arr in (('gate', g), ('local', bl[0]), ('global', bl[1])):
                    save_png(heat_overlay(img, arr, 0.6), os.path.join(pdir, f'{tag}_{nm}.png'))
                cells.append(('gate', heat_overlay(img, g, 0.6)))
            for meth in a.methods:
                if meth == 'occlusion':
                    cam = occlusion_map(wrap, x, region)
                else:
                    with CAMS[meth](model=wrap, target_layers=model.cam_layers()) as cm_:
                        cam = cm_(input_tensor=x, targets=[RegionTarget(region)])[0]
                cam = np.nan_to_num(cam)
                if fig:
                    save_png(heat_overlay(img, cam), os.path.join(pdir, f'{tag}_{meth}.png'))
                    cells.append((meth, heat_overlay(img, cam)))
                d = deletion(wrap, x, region, cam, rng)
                at = attribution(cam, gt)
                per_image.append(dict(experiment=exp, label=lab, id=iid, method=meth,
                                      dice=float(2 * (pred & gt).sum() / max(pred.sum() + gt.sum(), 1)), **d, **at))
            if fig:
                grid[iid].append((lab, img, gt, cells))
            print(f'[XAI] {exp} {iid} done')
        del model, wrap
        torch.cuda.empty_cache()
    # combined figures (built from the same arrays as the panel files)
    import matplotlib.pyplot as plt
    ps.setup()
    for iid, rows in grid.items():
        ncol = 2 + max(len(r[3]) for r in rows)
        fig, axs = plt.subplots(len(rows), ncol, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / ncol * len(rows)),
                                squeeze=False)
        for r, (lab, img, gt, cells) in enumerate(rows):
            items = [('image', img), ('GT', ps.overlay(img, gt, ps.POLYP, 0.5))] + list(cells)
            for c in range(ncol):
                ax = axs[r, c]
                ax.axis('off')
                if c < len(items):
                    ax.imshow(items[c][1])
                    if r == 0:
                        ax.set_title(items[c][0])
            axs[r, 0].text(-0.05, 0.5, lab, transform=axs[r, 0].transAxes, rotation=90, ha='right', va='center')
        ps.save(fig, out, f'xai_{iid.replace("/", "_")}_combined')
    keys = list(per_image[0].keys()) if per_image else []
    with open(os.path.join(out, 'xai_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_image)
    summ = []
    for exp in a.experiments:
        for meth in a.methods:
            rs = [r for r in per_image if r['experiment'] == exp and r['method'] == meth]
            if not rs:
                continue
            s = dict(experiment=exp, method=meth, n=len(rs))
            for k in ['share_gt', 'share_boundary', 'share_outside', 'ratio_gt'] + \
                     [f'{n}_{k_}' for k_ in KS for n in ('map', 'rand')]:
                s[k] = float(np.mean([r[k] for r in rs]))
            g = np.array([np.mean([r[f'rand_{k_}'] - r[f'map_{k_}'] for k_ in KS]) for r in rs])
            s['deletion_gain'] = float(g.mean())
            bs = np.random.RandomState(1).randint(0, len(g), size=(10000, len(g)))    # 95 % CI over images
            s['deletion_gain_lo'], s['deletion_gain_hi'] = (float(v) for v in np.percentile(g[bs].mean(1), [2.5, 97.5]))
            summ.append(s)
    if summ:
        with open(os.path.join(out, 'xai_summary.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
            w.writeheader()
            w.writerows(summ)
        for s in summ:
            print(f'[XAI] {s["experiment"]:40s} {s["method"]:10s} share_gt {s["share_gt"]:.3f} '
                  f'deletion_gain {s["deletion_gain"]:+.3f} [{s["deletion_gain_lo"]:+.3f}, {s["deletion_gain_hi"]:+.3f}] '
                  f'n {s["n"]} (map drop minus random drop; > 0 = faithful)')
    print('[DONE] xai')


if __name__ == '__main__':
    main()
