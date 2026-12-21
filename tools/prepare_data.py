"""
Data preparation for the standard polyp protocol (train Kvasir 900 + ClinicDB 550; test 5 sets).

datasets_raw/ is read only. Outputs:
  datasets_prepared/manifest.csv        one row per image: id, set, source, role, fold, group, size, md5, mask stats,
                                         highest NCC to another image (train) / to any train image (test)
  datasets_prepared/test_unique.json    per test set: ids kept after removing byte-identical copies (first id kept)
  datasets_prepared/ncc_pairs.tsv       all pairs with NCC >= --report_thr (train-train, train-test, test-test)
  datasets_prepared/prepare_report.md   counts, duplicates, groups, fold sizes, leakage check
  datasets_prepared/_checks/*.png       check sheets to look at BY EYE (few large files)
  splits/folds_v2.json                  5 grouped folds over the train images (seed 42), the only split file used

Grouping (a group never crosses folds):
  * near duplicates: high-pass NCC of a centre-cropped grey thumbnail >= --group_thr (any two train images)
  * ClinicDB video sequences: frames keep their original numbers (1-612) and each video is a contiguous range.
    ClinicDB is cut into CONTIGUOUS BLOCKS, only at strong scene changes between neighbouring train frames: low-pass
    NCC of a 16 x 16 grey thumbnail < --cut_lp AND mask IoU < --cut_iou. Every weaker break is merged, because
    merging two videos cannot leak while splitting one video can. History: high-pass NCC links gave
    519 single-frame groups; low-pass / IoU links gave 128 pieces for 29 videos.
Folds: per source (Kvasir / ClinicDB), groups are shuffled (seed) and placed largest first into the fold that is
furthest below its share.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

TEST_SETS = ['Kvasir', 'CVC-ClinicDB', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300']
THUMB = 64
CROP = 0.70          # central crop before the thumbnail: black borders / text overlays would inflate NCC
LP = 16              # low-pass thumbnail for ClinicDB sequence links
MT = 64              # mask thumbnail for the mask IoU of neighbouring frames


def mask_iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def highpass(a):
    k = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
    h, w = a.shape
    p = np.pad(a, 2, mode='edge')
    b = sum(k[i] * p[i:i + h, :] for i in range(5))
    b = sum(k[i] * b[:, i:i + w] for i in range(5))
    return a - b


def process(item):
    img_p, msk_p = item['img'], item['mask']
    with open(img_p, 'rb') as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    im = Image.open(img_p).convert('RGB')
    w, h = im.size
    cw, ch = int(w * CROP), int(h * CROP)
    l, t = (w - cw) // 2, (h - ch) // 2
    a = np.asarray(im.crop((l, t, l + cw, t + ch)).convert('L').resize((THUMB, THUMB), Image.BILINEAR),
                   dtype=np.float32)
    v = highpass(a).ravel()
    sd = float(v.std())
    v = v - v.mean()
    v /= max(float(np.linalg.norm(v)), 1e-6)
    lp = np.asarray(im.crop((l, t, l + cw, t + ch)).convert('L').resize((LP, LP), Image.BOX), dtype=np.float32).ravel()
    lp = lp - lp.mean()
    lp /= max(float(np.linalg.norm(lp)), 1e-6)
    m = np.asarray(Image.open(msk_p).convert('L')) > 127
    mt = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((MT, MT), Image.BILINEAR)) > 127
    mh, mw = m.shape
    lab, n = ndi.label(m)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    with open(msk_p, 'rb') as f:
        mmd5 = hashlib.md5(f.read()).hexdigest()
    return dict(md5=md5, mask_md5=mmd5, w=w, h=h, mask_w=mw, mask_h=mh, area_frac=float(m.mean()), n_comp=int(n),
                largest_comp_frac=float(sizes.max() / m.size), feat_sd=sd, feat=v.astype(np.float32),
                lp=lp.astype(np.float32), mthumb=mt)


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def assign_folds(groups, k, seed):
    """groups: list of dict(key, stratum, n). Returns key -> fold. Deterministic."""
    rng = random.Random(seed)
    out, by = {}, defaultdict(list)
    for g in groups:
        by[g['stratum']].append(g)
    for st in sorted(by):
        gs = sorted(by[st], key=lambda g: g['key'])
        rng.shuffle(gs)
        gs.sort(key=lambda g: -g['n'])                   # stable: ties keep the shuffled order
        total = sum(g['n'] for g in gs)
        cur = [0] * k
        for g in gs:
            f = max(range(k), key=lambda i: (total / k - cur[i]) / (total / k))
            out[g['key']] = f
            cur[f] += g['n']
    return out


# ----------------------------------------------------------------------------- check sheets (PIL only)
def tile(path, size, mask_path=None):
    im = Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR)
    if mask_path:
        m = np.asarray(Image.open(mask_path).convert('L').resize((size, size), Image.NEAREST)) > 127
        a = np.asarray(im).astype(np.float32)
        edge = m ^ ndi.binary_erosion(m, iterations=2)
        a[edge] = [0, 158, 115]                          # Okabe-Ito green outline
        im = Image.fromarray(a.astype(np.uint8))
    return im


def sheet(rows, path, cell=150, gap=4, label_h=14):
    """rows: list of (label, [(img_path, mask_path or None), ...])."""
    from PIL import ImageDraw
    if not rows:
        return
    ncol = max(len(r[1]) for r in rows)
    W = ncol * (cell + gap) + gap
    H = len(rows) * (cell + label_h + gap) + gap
    canvas = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    y = gap
    for label, cells in rows:
        d.text((gap, y), label[:160], fill=(0, 0, 0))
        for j, (ip, mp) in enumerate(cells):
            canvas.paste(tile(ip, cell, mp), (gap + j * (cell + gap), y + label_h))
        y += cell + label_h + gap
    canvas.save(path, optimize=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='datasets_raw')
    p.add_argument('--out', default='datasets_prepared')
    p.add_argument('--folds_out', default='splits/folds_v2.json')
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--group_thr', type=float, default=0.75, help='high-pass NCC >= this joins two train images (true copies >= 0.99; 0.60-0.71 chained unrelated smooth Kvasir images)')
    p.add_argument('--cut_lp', type=float, default=0.20, help='ClinicDB cut only if low-pass NCC of neighbours < this')
    p.add_argument('--cut_iou', type=float, default=0.10, help='... and mask IoU of neighbours < this')
    p.add_argument('--dup_thr', type=float, default=0.90, help='NCC >= this is reported as a near copy')
    p.add_argument('--report_thr', type=float, default=0.50, help='pairs >= this are written to ncc_pairs.tsv')
    p.add_argument('--flat_sd', type=float, default=1.0, help='high-pass SD below this: flat image, no NCC')
    p.add_argument('--workers', type=int, default=10)
    a = p.parse_args()

    # ---------------------------------------------------------------- list files
    items = []
    tr_img = os.path.join(a.src, 'TrainDataset', 'image')
    tr_msk = os.path.join(a.src, 'TrainDataset', 'masks')
    for fn in sorted(os.listdir(tr_img)):
        stem = os.path.splitext(fn)[0]
        src = 'ClinicDB' if re.fullmatch(r'\d+', stem) else 'Kvasir'
        items.append(dict(id=f'train/{stem}', set='train', source=src, role='train', stem=stem,
                          img=os.path.join(tr_img, fn), mask=os.path.join(tr_msk, fn)))
    for s in TEST_SETS:
        d = os.path.join(a.src, 'TestDataset', s)
        for fn in sorted(os.listdir(os.path.join(d, 'images'))):
            stem = os.path.splitext(fn)[0]
            items.append(dict(id=f'{s}/{stem}', set=s, source=s, role='test', stem=stem,
                              img=os.path.join(d, 'images', fn), mask=os.path.join(d, 'masks', fn)))
    missing = [it['mask'] for it in items if not os.path.isfile(it['mask'])]
    if missing:
        sys.exit(f'[ERROR] {len(missing)} masks missing, e.g. {missing[:3]}')
    cnt = Counter((it['set'], it['source']) for it in items)
    print('[DATA]', dict(cnt))
    expect = {('train', 'Kvasir'): 900, ('train', 'ClinicDB'): 550, ('Kvasir', 'Kvasir'): 100,
              ('CVC-ClinicDB', 'CVC-ClinicDB'): 62, ('CVC-ColonDB', 'CVC-ColonDB'): 380,
              ('ETIS-LaribPolypDB', 'ETIS-LaribPolypDB'): 196, ('CVC-300', 'CVC-300'): 60}
    if dict(cnt) != expect:
        sys.exit(f'[ERROR] counts differ from the protocol: {dict(cnt)}')

    # ---------------------------------------------------------------- per-image stats + features
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(process, items, chunksize=16))
    for it, r in zip(items, res):
        it.update(r)
    bad = [it['id'] for it in items if (it['w'], it['h']) != (it['mask_w'], it['mask_h'])]
    print(f'[DATA] image/mask size mismatch: {len(bad)} {bad[:5]}')
    empty = [it['id'] for it in items if it['area_frac'] == 0]
    print(f'[DATA] empty masks: {len(empty)} {empty[:5]}')

    N = len(items)
    F = np.stack([it['feat'] for it in items])
    flat = np.array([it['feat_sd'] < a.flat_sd for it in items])
    S = F @ F.T
    S[flat, :] = 0
    S[:, flat] = 0
    np.fill_diagonal(S, -1)
    role = np.array([it['role'] for it in items])
    tr = np.where(role == 'train')[0]
    te = np.where(role == 'test')[0]

    # ---------------------------------------------------------------- byte-identical copies
    by_md5 = defaultdict(list)
    for i, it in enumerate(items):
        by_md5[it['md5']].append(i)
    md5_groups = [g for g in by_md5.values() if len(g) > 1]
    md5_cross = [g for g in md5_groups if len({items[i]['role'] for i in g}) > 1]
    md5_train = [g for g in md5_groups if all(items[i]['role'] == 'train' for i in g)]
    unique = {s: [] for s in TEST_SETS}
    dup_rows = []
    for s in TEST_SETS:
        seen = {}
        for i in te:
            if items[i]['set'] != s:
                continue
            h = items[i]['md5']
            if h in seen:
                j = seen[h]
                dup_rows.append((s, items[j]['id'], items[i]['id'], items[j]['mask_md5'] == items[i]['mask_md5']))
            else:
                seen[h] = i
                unique[s].append(items[i]['id'])

    # ---------------------------------------------------------------- groups over train images
    uf = UnionFind(N)
    trs = set(tr.tolist())
    ii, jj = np.where(np.triu(S >= a.group_thr, 1))
    n_ncc_links = 0
    for i, j in zip(ii, jj):
        if i in trs and j in trs:
            uf.union(int(i), int(j))
            n_ncc_links += 1
    for g in md5_train:
        for j in g[1:]:
            uf.union(g[0], j)
    clin = sorted([i for i in tr if items[i]['source'] == 'ClinicDB'], key=lambda i: int(items[i]['stem']))
    seq_links, seq_breaks, neigh = 0, [], []
    for i, j in zip(clin[:-1], clin[1:]):
        lp = float(items[i]['lp'] @ items[j]['lp'])
        iou = mask_iou(items[i]['mthumb'], items[j]['mthumb'])
        neigh.append((items[i]['stem'], items[j]['stem'], lp, iou, i, j))
        if not (lp < a.cut_lp and iou < a.cut_iou):
            uf.union(i, j)
            seq_links += 1
        else:
            seq_breaks.append((items[i]['stem'], items[j]['stem'], lp, iou, i, j))
    roots = {}
    for i in tr:
        r = uf.find(int(i))
        roots.setdefault(r, []).append(int(i))
    groups = []
    for r, mem in roots.items():
        key = items[min(mem)]['id']
        srcs = {items[i]['source'] for i in mem}
        for i in mem:
            items[i]['group'] = key
        groups.append(dict(key=key, stratum='+'.join(sorted(srcs)), n=len(mem), members=mem))
    gsize = Counter()
    for g in groups:
        gsize[(g['stratum'], g['n'])] += 1
    largest = sorted(groups, key=lambda g: -g['n'])[:10]
    print(f'[GROUPS] {len(groups)} groups; NCC links {n_ncc_links}; ClinicDB sequence links {seq_links}, '
          f'breaks {len(seq_breaks)}; largest: {[(g["key"], g["n"]) for g in largest]}')
    for st in sorted({g['stratum'] for g in groups}):
        tot = sum(g['n'] for g in groups if g['stratum'] == st)
        big = max(g['n'] for g in groups if g['stratum'] == st)
        if big > tot / a.k:
            print(f'[WARN] stratum {st}: largest group {big} > 1/{a.k} of {tot} images -> folds will be unequal')

    # ---------------------------------------------------------------- folds
    fold_of_group = assign_folds(groups, a.k, a.seed)
    folds = {str(f): [] for f in range(a.k)}
    for g in groups:
        f = fold_of_group[g['key']]
        for i in g['members']:
            items[i]['fold'] = f
            folds[str(f)].append(items[i]['id'])
    for f in folds:
        folds[f].sort()
    for i in te:
        items[i]['fold'] = -1
        items[i]['group'] = ''
    # leakage check: no NCC >= group_thr pair and no md5 copy between two different train folds
    n_cross = 0
    for i, j in zip(ii, jj):
        if i in trs and j in trs and items[i]['fold'] != items[j]['fold']:
            n_cross += 1
    if n_cross:
        sys.exit(f'[ERROR] {n_cross} near-duplicate pairs cross folds')
    all_ids = sorted(sum(folds.values(), []))
    assert len(all_ids) == len(set(all_ids)) == len(tr), 'fold lists must cover each train image once'
    fold_tab = []
    for f in range(a.k):
        c = Counter(items[i]['source'] for i in tr if items[i]['fold'] == f)
        ng = sum(1 for g in groups if fold_of_group[g['key']] == f)
        fold_tab.append((f, c['Kvasir'], c['ClinicDB'], ng))
        print(f'[FOLD] {f}: Kvasir {c["Kvasir"]}, ClinicDB {c["ClinicDB"]}, groups {ng}')

    # ---------------------------------------------------------------- best NCC
    S_tr = S[:, tr]
    best_tr = S_tr.max(1)
    best_tr_idx = tr[S_tr.argmax(1)]
    for i, it in enumerate(items):
        if it['role'] == 'train':           # best NCC to a train image of ANOTHER group (= across folds or same fold)
            row = S[i, tr].copy()
            row[[k for k, t in enumerate(tr) if items[t]['group'] == it['group']]] = -1
            it['best_ncc'] = float(row.max())
            it['best_ncc_id'] = items[tr[int(row.argmax())]]['id']
        else:
            it['best_ncc'] = float(best_tr[i])
            it['best_ncc_id'] = items[best_tr_idx[i]]['id']

    # ---------------------------------------------------------------- write outputs
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, '_checks')
    os.makedirs(ck, exist_ok=True)
    os.makedirs(os.path.dirname(a.folds_out), exist_ok=True)
    cols = ['id', 'set', 'source', 'role', 'fold', 'group', 'stem', 'w', 'h', 'md5', 'mask_md5', 'area_frac',
            'n_comp', 'largest_comp_frac', 'feat_sd', 'best_ncc', 'best_ncc_id', 'img', 'mask']
    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        for it in items:
            wr.writerow(it)
    with open(a.folds_out, 'w') as f:
        json.dump(dict(version='folds_v2', k=a.k, seed=a.seed, group_thr=a.group_thr, cut_lp=a.cut_lp,
                       cut_iou=a.cut_iou, clinicdb='contiguous blocks cut at strong scene changes', lp_thumb=LP, mask_thumb=MT,
                       crop=CROP, thumb=THUMB, n_train=len(tr), n_groups=len(groups),
                       note='grouped folds over TrainDataset (Kvasir 900 + ClinicDB 550); val = fold k, '
                            'train = the other folds; test sets are never part of a fold',
                       folds=folds), f, indent=1)
    with open(os.path.join(a.out, 'test_unique.json'), 'w') as f:
        json.dump(dict(note='byte-identical test images removed (first id of each md5 group kept)',
                       unique=unique, removed=[dict(set=s, kept=k_, removed=r, same_mask=m)
                                               for s, k_, r, m in dup_rows]), f, indent=1)
    pairs = []
    ii2, jj2 = np.where(np.triu(S >= a.report_thr, 1))
    for i, j in zip(ii2, jj2):
        pairs.append((float(S[i, j]), items[i]['id'], items[i]['role'], items[j]['id'], items[j]['role']))
    pairs.sort(reverse=True)
    with open(os.path.join(a.out, 'ncc_pairs.tsv'), 'w') as f:
        f.write('ncc\tid_a\trole_a\tid_b\trole_b\n')
        for r in pairs:
            f.write('%.4f\t%s\t%s\t%s\t%s\n' % r)

    # check sheets
    cross = sorted([(float(best_tr[i]), i, int(best_tr_idx[i])) for i in te], reverse=True)
    rows = [(f'{items[i]["id"]}  <->  {items[j]["id"]}  NCC {s:.3f}', [(items[i]['img'], items[i]['mask']),
                                                                       (items[j]['img'], items[j]['mask'])])
            for s, i, j in cross[:24]]
    sheet(rows, os.path.join(ck, 'test_vs_train_top24.png'))
    # ClinicDB: every sequence boundary (last frame before | first frame after) and the weakest links
    rows = [(f'BREAK {x} | {y}  lowpass {lp:.2f}  maskIoU {iou:.2f}  (fold {items[i]["fold"]} | {items[j]["fold"]})',
             [(items[i]['img'], items[i]['mask']), (items[j]['img'], items[j]['mask'])])
            for x, y, lp, iou, i, j in seq_breaks[:80]]
    sheet(rows, os.path.join(ck, 'clinicdb_sequence_breaks.png'), cell=120)
    weak = sorted([n_ for n_ in neigh if not (n_[2] < a.cut_lp and n_[3] < a.cut_iou)],
                  key=lambda n_: max(n_[2] - a.cut_lp, n_[3] - a.cut_iou))[:30]
    rows = [(f'LINK {x} - {y}  lowpass {lp:.2f}  maskIoU {iou:.2f}  (weakest links: same video?)',
             [(items[i]['img'], items[i]['mask']), (items[j]['img'], items[j]['mask'])])
            for x, y, lp, iou, i, j in weak]
    sheet(rows, os.path.join(ck, 'clinicdb_weakest_links.png'), cell=120)
    for st in ('ClinicDB', 'Kvasir'):
        gs = sorted([g for g in groups if g['stratum'] == st], key=lambda g: -g['n'])
        if st == 'ClinicDB':                     # in frame order: one row per sequence
            gs = sorted([g for g in gs if g['n'] > 1],
                        key=lambda g: min(int(items[i]['stem']) for i in g['members']))[:45]
        rows = []
        for g in gs[:45]:
            mem = sorted(g['members'], key=lambda i: (len(items[i]['stem']), items[i]['stem']))
            if st == 'ClinicDB':
                mem = sorted(g['members'], key=lambda i: int(items[i]['stem']))
            pick = [mem[int(round(q * (len(mem) - 1)))] for q in (0, 0.25, 0.5, 0.75, 1)] if len(mem) > 5 else mem
            rows.append((f'group {g["key"]}  n={g["n"]}  fold {fold_of_group[g["key"]]}  '
                         f'({", ".join(items[i]["stem"] for i in pick)})',
                         [(items[i]['img'], items[i]['mask']) for i in pick]))
        sheet(rows, os.path.join(ck, 'groups_ClinicDB_sequences.png' if st == 'ClinicDB' else
                                 f'groups_{st}_largest.png'), cell=120)
    # pairs just above / below the grouping threshold (is the threshold right?)
    band = [r for r in pairs if r[2] == 'train' and r[4] == 'train' and a.group_thr - 0.10 <= r[0] < a.group_thr + 0.10]
    rng = random.Random(0)
    band = rng.sample(band, min(30, len(band)))
    band.sort(reverse=True)
    idx = {it['id']: it for it in items}
    rows = [(f'NCC {s:.3f}  {x} - {y}  ({"SAME group" if s >= a.group_thr else "split allowed"})',
             [(idx[x]['img'], idx[x]['mask']), (idx[y]['img'], idx[y]['mask'])]) for s, x, _, y, _ in band]
    sheet(rows, os.path.join(ck, f'train_pairs_near_thr_{a.group_thr:.2f}.png'))
    rows = [(f'{s}: {k_} == {r}  (masks {"same" if m else "DIFFERENT"})', [(idx[k_]['img'], idx[k_]['mask']),
                                                                            (idx[r]['img'], idx[r]['mask'])])
            for s, k_, r, m in dup_rows]
    sheet(rows, os.path.join(ck, 'test_byte_copies.png'))

    # ---------------------------------------------------------------- report
    hist_bins = [-1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    L = ['# Data preparation report', '',
         f'Images: {dict(cnt)}', f'Image / mask size mismatches: {len(bad)}; empty masks: {len(empty)} {empty[:10]}',
         f'Flat images (high-pass SD < {a.flat_sd}, no NCC): {int(flat.sum())}', '',
         '## Byte-identical copies (md5)',
         f'- groups: {len(md5_groups)}; across train/test: {len(md5_cross)}; inside train: {len(md5_train)}',
         f'- test copies removed for the "unique" evaluation: {Counter(r[0] for r in dup_rows)}; '
         f'copies with a different mask: {sum(1 for r in dup_rows if not r[3])}',
         f'- unique test images: { {s: len(v) for s, v in unique.items()} }', '',
         '## Near copies between test and train (highest NCC of each test image to any train image)',
         '| test set | ' + ' | '.join(f'{hist_bins[i]:.2f}-{hist_bins[i + 1]:.2f}' for i in range(1, len(hist_bins) - 1))
         + f' | >= {a.dup_thr} |', '|---|' + '---:|' * (len(hist_bins) - 1)]
    for s in TEST_SETS:
        v = np.array([items[i]['best_ncc'] for i in te if items[i]['set'] == s])
        h, _ = np.histogram(v, bins=hist_bins[1:])
        L.append(f'| {s} | ' + ' | '.join(str(x) for x in h) + f' | {int((v >= a.dup_thr).sum())} |')
    L += ['', 'ClinicDB test frames keep their original numbers and sit between train frames of the same videos '
          '(seen-centre test, as in all papers using this protocol); the generalisation claim uses ColonDB, ETIS '
          'and CVC-300 only.', '',
          '## Groups and folds',
          f'- grouping: high-pass NCC >= {a.group_thr} between any two train images ({n_ncc_links} links); '
          f'ClinicDB contiguous blocks, cut only where low-pass NCC < {a.cut_lp} and mask IoU < {a.cut_iou} '
          f'({seq_links} links, {len(seq_breaks)} breaks = {len(seq_breaks) + 1} ClinicDB sequences; the original '
          f'CVC-ClinicDB has 29 videos)',
          f'- neighbouring-frame low-pass NCC histogram (bins -1/0.3/0.5/0.6/0.7/0.8/0.9/1): '
          f'{np.histogram([n_[2] for n_ in neigh], bins=[-1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01])[0].tolist()}',
          f'- neighbouring-frame mask IoU histogram (bins 0/0.05/0.1/0.2/0.3/0.5/0.7/1): '
          f'{np.histogram([n_[3] for n_ in neigh], bins=[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.01])[0].tolist()}',
          f'- {len(groups)} groups; largest 10: {[(g["key"], g["n"]) for g in largest]}',
          f'- group sizes by source: {dict(sorted(gsize.items()))}',
          f'- ClinicDB sequence breaks (frame a -> b, low-pass NCC, mask IoU): '
          f'{[(x, y, round(lp, 2), round(iou, 2)) for x, y, lp, iou, _, _ in seq_breaks]}', '',
          '| fold | Kvasir | ClinicDB | groups |', '|---:|---:|---:|---:|']
    L += [f'| {f} | {k_} | {c} | {g} |' for f, k_, c, g in fold_tab]
    L += ['', f'Leakage check: 0 NCC >= {a.group_thr} pairs and 0 byte copies cross folds (asserted).', '',
          '## Check by eye', '- _checks/test_vs_train_top24.png: are the closest test-train pairs the same polyp?',
          '- _checks/groups_ClinicDB_sequences.png: one row per sequence (frame order): ONE video per row?',
          '- _checks/clinicdb_sequence_breaks.png: each break = a new video? (a break inside a video = leak risk)',
          '- _checks/clinicdb_weakest_links.png: the weakest links: still the same video?',
          '- _checks/groups_Kvasir_largest.png: are grouped Kvasir images really near copies?',
          f'- _checks/train_pairs_near_thr_{a.group_thr:.2f}.png: pairs just above / below the threshold',
          '- _checks/test_byte_copies.png: byte-identical test images and their masks']
    with open(os.path.join(a.out, 'prepare_report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('[DONE] manifest, folds, report, check sheets written')


if __name__ == '__main__':
    main()
