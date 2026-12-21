"""
PolypGen single frames as an external test set. Runs no segmentation model, writes no score.
Reads the images unzipped to --src (node-local disk), finds empty masks and near copies, proposes clusters, draws sheets.
Near copies: high-pass NCC >= 0.90 (same features as prepare_data.py) to a training image, to one of the five test sets or to an
earlier PolypGen image. Pairs with a high DINOv3 cosine are only LISTED (other crop or overlay), to be checked by eye.
Output: datasets_prepared/polypgen/{manifest.csv, pairs.csv, report.txt, sheet_*.png}
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from data import normalise, read_manifest  # noqa: E402
from models.common import ViTFeatures  # noqa: E402
from prepare_data import UnionFind, process, sheet  # noqa: E402

COL = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (213, 94, 0), (0, 114, 178), (204, 121, 167)]
DUP, FLAT, NEIGH, FAR = 0.90, 1.0, 0.90, 0.95


def embed(rows):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = ViTFeatures('dinov3_sp').vit.eval().to(dev)
    out = []
    with torch.no_grad():
        for r in rows:
            im = Image.open(r['img']).convert('RGB')
            w, h = im.size
            im = im.crop((int(.15 * w), int(.15 * h), int(.85 * w), int(.85 * h))).resize((352, 352), Image.BILINEAR)
            x = torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].float() / 255
            out.append(net(normalise(x.to(dev))).float().cpu().numpy().ravel())
    e = np.stack(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    a = p.parse_args()
    out = os.path.join(ROOT, 'datasets_prepared', 'polypgen')
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'report.txt'), 'w')

    def say(s):
        print(s)
        log.write(s + '\n')
    new = []
    for c in range(1, 7):
        d = os.path.join(a.src, f'data_C{c}')
        key = lambda n: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', n)]  # noqa: E731
        for fn in sorted(os.listdir(os.path.join(d, f'images_C{c}')), key=key):
            if not fn.endswith('.jpg') or fn.startswith('.'):
                continue
            stem = fn[:-4].rstrip(']')          # C3_EndoCV2021_00489].jpg: typo in the release, its mask has no ]
            m = os.path.join(d, f'masks_C{c}', stem + '_mask.jpg')
            if not os.path.isfile(m):
                m = os.path.join(d, f'masks_C{c}', stem + '.jpg')
            if not os.path.isfile(m):
                say(f'[NO MASK] C{c}/{stem}: no mask file with this name -> excluded')
                continue
            new.append(dict(id=f'C{c}/{stem}', centre=f'C{c}', stem=stem, img=os.path.join(d, f'images_C{c}', fn), mask=m))
    old = read_manifest(ROOT)
    with ProcessPoolExecutor(8) as ex:
        fn_, fo = list(ex.map(process, new, chunksize=16)), list(ex.map(process, old, chunksize=16))
    N, rows = len(new), new + old
    F = np.stack([f['feat'] for f in fn_ + fo])
    F[[f['feat_sd'] < FLAT for f in fn_ + fo]] = 0
    S = F[:N] @ F.T
    E = embed(rows)
    C = E[:N] @ E.T
    S[np.arange(N), np.arange(N)] = C[np.arange(N), np.arange(N)] = -1
    say(f'[DATA] {N} PolypGen single frames ' + str(dict(Counter(r["centre"] for r in new))) + f'; {len(old)} existing images')
    pairs = []
    for i, r in enumerate(new):
        r.update(w=fn_[i]['w'], h=fn_[i]['h'], area_frac=fn_[i]['area_frac'], n_comp=fn_[i]['n_comp'], exclude='')
        if (fn_[i]['mask_w'], fn_[i]['mask_h']) != (r['w'], r['h']):
            say(f'[SIZE] {r["id"]}: image {r["w"]}x{r["h"]}, mask {fn_[i]["mask_w"]}x{fn_[i]["mask_h"]} -> excluded')
            r['exclude'] = 'mask size'
        j = N + int(S[i, N:].argmax())
        r['ncc_old'], r['ncc_old_id'] = float(S[i, j]), rows[j]['id']
        earlier = S[i, :i]
        if r['exclude']:
            pass
        elif r['area_frac'] == 0:
            r['exclude'] = 'empty mask'
        elif r['ncc_old'] >= DUP:
            r['exclude'] = f'copy of {rows[j]["role"]} image'
        elif i and earlier.max() >= DUP:
            r['exclude'] = 'copy of earlier PolypGen image'
            pairs.append(('ncc_new', i, int(earlier.argmax()), float(earlier.max())))
        if r['ncc_old'] >= 0.60:
            pairs.append(('ncc_old', i, j, r['ncc_old']))
        k = N + int(C[i, N:].argmax())
        r['cos_old'], r['cos_old_id'] = float(C[i, k]), rows[k]['id']
    # clusters: same patient prefix (C1 "144OLCV1_", C4 "12_"), neighbours in file order, or very similar, inside one centre
    uf, pre = UnionFind(N), {}
    for i, r in enumerate(new):
        m = re.match(r'(\d+OLCV\d+|\d+(?=_endocv))', r['stem'])
        if m and r['centre'] in ('C1', 'C4'):
            uf.union(i, pre.setdefault((r['centre'], m.group(1)), i))
        if i and new[i - 1]['centre'] == r['centre'] and C[i, i - 1] >= NEIGH:
            uf.union(i, i - 1)
        for j in np.where((C[i, :i] >= FAR) | (S[i, :i] >= 0.75))[0]:
            if new[j]['centre'] == r['centre']:
                uf.union(i, int(j))
    for i, r in enumerate(new):
        r['cluster'] = uf.find(i)
    for c in sorted({r['centre'] for r in new}):
        q = [r for r in new if r['centre'] == c]
        k = [r for r in q if not r['exclude']]
        n = Counter(r['cluster'] for r in k)
        say(f'[{c}] {len(q)} frames, kept {len(k)}, excluded {dict(Counter(r["exclude"] for r in q if r["exclude"]))}; '
            f'proposed clusters {len(n)}, largest {max(n.values()) if n else 0}; sizes {Counter((r["w"], r["h"]) for r in q).most_common(3)}')
    prim = [r for r in new if not r['exclude'] and r['centre'] != 'C4']
    say(f'[PRIMARY] C1 C2 C3 C5 C6: {len(prim)} images, {len({r["cluster"] for r in prim})} proposed clusters; '
        f'polyp area < 1 %: {sum(r["area_frac"] < .01 for r in prim)}, < 0.05 %: {sum(r["area_frac"] < .0005 for r in prim)}')
    cols = ['id', 'centre', 'stem', 'w', 'h', 'area_frac', 'n_comp', 'exclude', 'cluster', 'ncc_old', 'ncc_old_id', 'cos_old', 'cos_old_id', 'img', 'mask']
    with open(os.path.join(out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in new:
            w.writerow(dict(r, img=os.path.relpath(r['img'], a.src), mask=os.path.relpath(r['mask'], a.src)))
    with open(os.path.join(out, 'pairs.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'polypgen_id', 'other_id', 'value'])
        for kind, i, j, v in sorted(pairs, key=lambda t: -t[3]):
            w.writerow([kind, new[i]['id'], rows[j]['id'], f'{v:.4f}'])
    cell = lambda r: (r['img'], r['mask'])  # noqa: E731
    byid = {r['id']: r for r in old}
    sheet([(f'NCC {v:.3f}  {new[i]["id"]} - {rows[j]["id"]}', [cell(new[i]), cell(rows[j])])
           for kind, i, j, v in sorted(pairs, key=lambda t: abs(t[3] - DUP))[:40]], os.path.join(out, 'sheet_ncc_near_threshold.png'))
    top = sorted((r for r in new if not r['exclude']), key=lambda r: -r['cos_old'])[:60]
    for k in (0, 1):
        sheet([(f'cos {r["cos_old"]:.3f} ncc {r["ncc_old"]:.2f}  {r["id"]} - {r["cos_old_id"]}', [cell(r), cell(byid[r['cos_old_id']])])
               for r in top[30 * k:30 * k + 30]], os.path.join(out, f'sheet_cosine_top_{k + 1}.png'))
    for c in sorted({r['centre'] for r in new}):
        idx = [i for i in range(N) if new[i]['centre'] == c]
        for part in range(0, len(idx), 150):
            sub = idx[part:part + 150]
            im = Image.new('RGB', (15 * 112, ((len(sub) + 14) // 15) * 126), 'white')
            d = ImageDraw.Draw(im)
            for k, i in enumerate(sub):
                x0, y0 = (k % 15) * 112, (k // 15) * 126
                d.rectangle([x0 + 1, y0 + 13, x0 + 110, y0 + 124], fill=(0, 0, 0) if new[i]['exclude'] else COL[new[i]['cluster'] % 6])
                im.paste(Image.open(new[i]['img']).convert('RGB').resize((100, 100), Image.BILINEAR), (x0 + 6, y0 + 19))
                d.text((x0 + 2, y0 + 1), f'{part + k} c{new[i]["cluster"]} {C[i, i - 1] if i else 0:.2f}', fill='black')
            im.save(os.path.join(out, f'sheet_{c}_{part // 150 + 1}.png'))
    log.close()


if __name__ == '__main__':
    main()
