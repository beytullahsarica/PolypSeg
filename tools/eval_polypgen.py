"""
External test on PolypGen single frames (set and tests fixed before scoring). Read once; no choice is made on it.
Models: the all-image runs (3 seeds each). Primary set: centres C1 C2 C3 C5 C6 without the excluded images; C4 reported apart.
Tests (Holm over 3, family PG): DinoFuse minus Polyp-PVT under the standard recipe, mixing only and the full recipe, per-image
Dice averaged over seeds; units: groups of splits/polypgen_clusters_v1.csv (cautious = primary claim rule with fine), sign flips + bootstrap.
Output: results_polypgen/per_image.csv, summary.csv, tests.csv
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from cluster_tests import boot_ci, holm, perm_p, sums  # noqa: E402
from data import EvalSet, eval_collate  # noqa: E402
from models import get_model  # noqa: E402
from train import load_ckpt  # noqa: E402
from utils.inference import evaluate, predict  # noqa: E402

MODELS = {   # name -> results folder (all-image runs, seeds 0-2)
    'polyppvt_b2_base': 'results_full', 'polyppvt_b2_B': 'results_rev_full', 'polyppvt_b2_msBc': 'results_full',
    'ugf_t4base': 'results_rev_full', 'ugf_t4B': 'results_rev_full', 'ugf_t4msBc': 'results_rev_full',
    'ugf_t4Bc': 'results_full', 'ugf_b4vbt4msBc': 'results_full'}       # last two: descriptive only
TESTS = [('standard recipe', 'ugf_t4base', 'polyppvt_b2_base'), ('mixing only', 'ugf_t4B', 'polyppvt_b2_B'),
         ('full recipe', 'ugf_t4msBc', 'polyppvt_b2_msBc')]
PRIMARY = ('C1', 'C2', 'C3', 'C5', 'C6')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    a = p.parse_args()
    out = os.path.join(ROOT, 'results_polypgen')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, 'splits', 'polypgen_clusters_v1.csv')) as f:
        grp = {r['id']: r for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, 'datasets_prepared', 'polypgen', 'manifest.csv')) as f:
        rows = [dict(r, img=os.path.join(a.src, r['img']), mask=os.path.join(a.src, r['mask']))
                for r in csv.DictReader(f) if not r['exclude']]
    if {r['id'] for r in rows} != set(grp):
        sys.exit('FAILED: manifest and frozen group file disagree')
    print(f'[DATA] {len(rows)} images: ' + ', '.join(f'{c} {sum(r["centre"] == c for r in rows)}' for c in sorted({r["centre"] for r in rows})))
    loader = torch.utils.data.DataLoader(EvalSet(rows, 352), batch_size=16, shuffle=False, num_workers=8,
                                         collate_fn=eval_collate, pin_memory=True)
    pool = ProcessPoolExecutor(8)
    dice, per = defaultdict(dict), []
    for m, where in MODELS.items():
        for s in (0, 1, 2):
            d = os.path.join(ROOT, where, f'ps_{m}_full_s{s}')
            with open(os.path.join(d, 'config.json')) as f:
                cfg = json.load(f)
            if not cfg.get('full_train') or cfg['seed'] != s:
                sys.exit(f'FAILED: {d} is not an all-image run of seed {s}')
            net = get_model(cfg['model'], cfg['model_opts']).cuda()
            load_ckpt(net, os.path.join(d, 'best_model.pth'))
            pv = predict(net, loader, 'cuda', 352, True)
            res = evaluate(pv['probs'], pv['gts'], pool, full=False)
            for i, r in zip(pv['ids'], res):
                dice[m].setdefault(i, []).append(r['dice'])
                per.append(dict(model=m, seed=s, id=i, dice=r['dice'], iou=r['iou']))
            prim = [r['dice'] for i, r in zip(pv['ids'], res) if i.split('/')[0] in PRIMARY]
            print(f'[EVAL] {m:18s} seed {s}: primary mean Dice {np.mean(prim):.4f} ({len(prim)} images)')
            del net
            torch.cuda.empty_cache()
    with open(os.path.join(out, 'per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'seed', 'id', 'dice', 'iou'])
        w.writeheader()
        w.writerows(per)
    D = {m: {i: float(np.mean(v)) for i, v in x.items()} for m, x in dice.items()}
    ids = [r['id'] for r in rows]
    summ = []
    for m in MODELS:
        seeds = [[q['dice'] for q in per if q['model'] == m and q['seed'] == s and q['id'].split('/')[0] in PRIMARY] for s in (0, 1, 2)]
        row = dict(model=m, primary=np.mean([np.mean(x) for x in seeds]), primary_sd=np.std([np.mean(x) for x in seeds], ddof=1))
        for c in PRIMARY + ('C4',):
            row[c] = np.mean([D[m][i] for i in ids if i.startswith(c + '/')])
        row['centre_mean'] = np.mean([row[c] for c in PRIMARY])
        summ.append(row)
        print(f'[SUMMARY] {m:18s} primary {row["primary"]:.4f} +- {row["primary_sd"]:.4f} | mean of 5 centres {row["centre_mean"]:.4f} | '
              + ' '.join(f'{c} {row[c]:.3f}' for c in PRIMARY + ('C4',)))
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    prim = [i for i in ids if i.split('/')[0] in PRIMARY]
    rec = []
    for lab, x, y in TESTS:
        d = np.array([D[x][i] - D[y][i] for i in prim])
        r = dict(test=f'{lab}: {x} - {y}', n=len(d), mean_diff=d.mean())
        for g in ('image', 'cautious', 'fine'):
            S, c = sums(d, [i if g == 'image' else grp[i][g] for i in prim])
            lo, hi = boot_ci(S, c)
            r.update({f'{g}_units': len(S), f'{g}_ci_lo': lo, f'{g}_ci_hi': hi, f'{g}_p': perm_p(S)})
        rec.append(r)
    for g in ('image', 'cautious', 'fine'):
        for r, q in zip(rec, holm([r[f'{g}_p'] for r in rec])):
            r[f'{g}_holm'] = q
    for r in rec:
        print(f'[TEST] {r["test"]:48s} {100 * r["mean_diff"]:+5.1f} pt | ' + ' | '.join(
            f'{g} n {r[f"{g}_units"]} [{100 * r[f"{g}_ci_lo"]:+.1f}, {100 * r[f"{g}_ci_hi"]:+.1f}] Holm {r[f"{g}_holm"]:.4f}'
            for g in ('image', 'cautious', 'fine')))
    with open(os.path.join(out, 'tests.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rec[0]))
        w.writeheader()
        w.writerows(rec)
    pool.shutdown()


if __name__ == '__main__':
    main()
