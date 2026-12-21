"""
Second search for PolypGen images that are copies of our 2,248 training / test images, robust to crop, scale and overlays
Candidates: 15 nearest images by DINOv3 cosine after trimming the dark border (PolypGen full view and centre);
each candidate is verified by SIFT matches + RANSAC similarity transform. Control: 100 training images with a random crop, scale, JPEG and a
black box must be found again. Runs no segmentation model. Output: datasets_prepared/polypgen/copies_sift.csv + sheet_sift_top.png
"""
import argparse
import csv
import io
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from data import normalise, read_manifest  # noqa: E402
from models.common import ViTFeatures  # noqa: E402
from prepare_data import sheet  # noqa: E402

TOP, MIN_INLIERS = 15, 25


def trimmed(path):
    im = Image.open(path).convert('RGB')
    g = np.asarray(im.convert('L')) > 30
    ys, xs = np.where(g.mean(1) > .25)[0], np.where(g.mean(0) > .25)[0]
    if len(ys) > 50 and len(xs) > 50:
        im = im.crop((int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1))
    s = 512 / max(im.size)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)


def centre(im, f=0.75):
    w, h = im.size
    return im.crop((int(w * (1 - f) / 2), int(h * (1 - f) / 2), int(w * (1 + f) / 2), int(h * (1 + f) / 2)))


def sift(im):
    g = cv2.createCLAHE(2.0, (8, 8)).apply(np.asarray(im.convert('L')))
    k, d = cv2.SIFT_create(1500, contrastThreshold=0.02).detectAndCompute(g, None)
    return np.float32([p.pt for p in k]).reshape(-1, 2), d


def inliers(a):
    (pa, da), (pb, db) = a
    if da is None or db is None or len(da) < 10 or len(db) < 10:
        return 0
    m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(m) < 8:
        return 0
    cv2.setRNGSeed(0)
    _, mask = cv2.estimateAffinePartial2D(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], ransacReprojThreshold=4.0)
    if mask is None:
        return 0
    ok = mask.ravel() > 0                # distinct places only: on-screen text and one highlight must not count as a copy
    return len({tuple(v) for v in (pa[[x.queryIdx for x in m]][ok] // 12).astype(int)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    a = p.parse_args()
    out = os.path.join(ROOT, 'datasets_prepared', 'polypgen')
    with open(os.path.join(out, 'manifest.csv')) as f:
        new = [r for r in csv.DictReader(f) if not r['exclude']]
    for r in new:
        r['img'], r['mask'] = os.path.join(a.src, r['img']), os.path.join(a.src, r['mask'])
    old = read_manifest(ROOT)
    ex = ProcessPoolExecutor(8)
    io_, in_ = list(ex.map(trimmed, [r['img'] for r in old], chunksize=16)), list(ex.map(trimmed, [r['img'] for r in new], chunksize=16))
    rng, ctrl, truth = random.Random(0), [], []
    for j in rng.sample([i for i, r in enumerate(old) if r['role'] == 'train'], 100):
        im = io_[j]
        f = rng.uniform(0.7, 0.95)
        w, h = int(im.width * f), int(im.height * f)
        x, y = rng.randint(0, im.width - w), rng.randint(0, im.height - h)
        im = im.crop((x, y, x + w, y + h)).resize((int(w * rng.uniform(.8, 1.3)), int(h * rng.uniform(.8, 1.3))), Image.BILINEAR)
        im.paste((0, 0, 0), (0, int(im.height * .7), int(im.width * .3), im.height))
        b = io.BytesIO()
        im.save(b, 'JPEG', quality=80)
        ctrl.append(Image.open(b).convert('RGB'))
        truth.append(j)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = ViTFeatures('dinov3_sp').vit.eval().to(dev)

    def emb(ims):
        e = []
        with torch.no_grad():
            for im in ims:
                x = torch.from_numpy(np.array(im.resize((352, 352), Image.BILINEAR))).permute(2, 0, 1)[None].float() / 255
                e.append(net(normalise(x.to(dev))).float().cpu().numpy().ravel())
        e = np.stack(e)
        return e / np.linalg.norm(e, axis=1, keepdims=True)
    Eo, Eoc = emb(io_), emb([centre(i) for i in io_])
    so = list(ex.map(sift, io_, chunksize=16))

    def search(ims):
        q, qc = emb(ims), emb([centre(i) for i in ims])
        C = np.maximum.reduce([q @ Eo.T, q @ Eoc.T, qc @ Eo.T, qc @ Eoc.T])
        cand = np.argsort(-C, axis=1)[:, :TOP]
        s = list(ex.map(sift, ims, chunksize=16))
        n = list(ex.map(inliers, [(s[i], so[j]) for i in range(len(ims)) for j in cand[i]], chunksize=32))
        n = np.array(n).reshape(len(ims), TOP)
        b = n.argmax(1)
        return cand, cand[np.arange(len(ims)), b], n.max(1)
    cand, best, n = search(ctrl)
    t = np.array(truth)
    inc = (cand == t[:, None]).any(1)
    print(f'[CONTROL] 100 altered copies: true image among the {TOP} candidates {inc.sum()}, verified (>= {MIN_INLIERS} inliers) '
          f'{((best == t) & (n >= MIN_INLIERS)).sum()}, wrong image verified {((best != t) & (n >= MIN_INLIERS)).sum()}; '
          f'inliers of found copies: 5th percentile {np.percentile(n[best == t], 5) if (best == t).any() else 0:.0f}')
    _, best, n = search(in_)
    order = np.argsort(-n)
    print(f'[POLYPGEN] {len(new)} images, >= {MIN_INLIERS} inliers: {(n >= MIN_INLIERS).sum()}; top values {n[order[:15]].tolist()}')
    with open(os.path.join(out, 'copies_sift.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['polypgen_id', 'old_id', 'old_role', 'inliers'])
        for i in order:
            w.writerow([new[i]['id'], old[best[i]]['id'], old[best[i]]['role'], int(n[i])])
    sheet([(f'{int(n[i])} inl {new[i]["id"][-16:]}', [(new[i]['img'], new[i]['mask']), (old[best[i]]['img'], old[best[i]]['mask'])])
           for i in order[:30]], os.path.join(out, 'sheet_sift_top.png'), cell=200)
    ex.shutdown()


if __name__ == '__main__':
    main()
