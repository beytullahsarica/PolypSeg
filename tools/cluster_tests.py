"""
Paired tests with CLUSTERS of related frames as the unit. CPU only.
Quantity: mean per-image Dice difference on the distinct unseen images, as in make_tables.py. Test: one random sign per
cluster (100,000 flips). CI: bootstrap over clusters (10,000). Groupings: "cautious" (primary) and "fine" (check).
Families (Holm inside each, members unchanged): main, recipe, full; A and B (equal training, controls) when their runs exist.
Seen sets have no cluster file: every image is its own cluster there (they stay in the main family, no claim is made).
Output: tables/cluster_tests.csv
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINAL = 'ugf_t4Bc'
FAMILIES = (('main', FINAL), ('ugf_unc', 'ugf_unc'), ('ugf_uncBc', 'ugf_uncBc'), ('ens', 'ens_ugf_t4Bc'))
UNSEEN = ('CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300')


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def sums(d, lab):
    _, inv = np.unique(lab, return_inverse=True)
    return np.bincount(inv, weights=d), np.bincount(inv).astype(float)


def perm_p(s, n=100000, seed=0, chunk=10000):
    rng, obs, hits = np.random.default_rng(seed), abs(s.sum()), 0
    for _ in range(n // chunk):
        hits += int((np.abs(rng.choice([-1.0, 1.0], size=(chunk, len(s))) @ s) >= obs - 1e-9).sum())
    return (hits + 1) / (n + 1)


def boot_ci(s, c, n=10000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def load(method, where, full=False, n_runs=0):
    """Per-image Dice averaged over the runs; None if runs are missing."""
    runs = sorted(glob.glob(os.path.join(ROOT, where, f'ps_{method}_{"full" if full else "f[0-9]"}_s[0-9]', 'test_per_image.csv')))
    if len(runs) < n_runs or not runs:
        return None
    acc = defaultdict(list)
    for r in runs:
        with open(r) as f:
            for q in csv.DictReader(f):
                if q['set'] != 'val':
                    acc[q['id']].append(float(q['dice']))
    return {i: float(np.mean(v)) for i, v in acc.items() if len(v) == len(runs)}


def main():
    with open(os.path.join(ROOT, 'splits', 'test_clusters_v1.csv')) as f:
        lab = {r['id']: r for r in csv.DictReader(f)}
    with open(os.path.join(ROOT, 'tables', 'distinct_unseen.json')) as f:
        distinct = json.load(f)['ids']
    print(f'[DATA] {len(distinct)} distinct unseen images; clusters ' + ', '.join(
        f'{g} {len({lab[i][g] for i in distinct})}' for g in ('cautious', 'fine')))
    fam, bad = defaultdict(list), 0      # family -> (name, set, differences, ids)

    def add(family, name, x, y, ids, s='unseen_pooled'):
        fam[family].append((name, s, np.array([x[i] - y[i] for i in ids]), ids))

    # main family: same members as tables/comparisons.csv; the mean difference must be reproduced
    with open(os.path.join(ROOT, 'tables', 'comparisons.csv')) as f:
        allrows = list(csv.DictReader(f))
    with open(os.path.join(ROOT, 'datasets_prepared', 'manifest.csv')) as f:
        files = [r for r in csv.DictReader(f) if r['role'] == 'test']
    first, in_set = set(), []
    for r in files:                      # distinct inside the set: same rule as make_tables (checked by n and mean below)
        if (r['set'], r['md5']) not in first:
            first.add((r['set'], r['md5']))
            in_set.append(r['id'])
    cache = {}

    def get(m):
        if m not in cache:
            if m.startswith('ens_'):         # five-fold ensemble + TTA: one per-image file
                with open(os.path.join(ROOT, 'results', f'{m}_tta', 'test_per_image.csv')) as f:
                    cache[m] = {q['id']: float(q['dice']) for q in csv.DictReader(f) if q['set'] != 'val'}
            else:
                cache[m] = load(m, 'results', n_runs=5)
        return cache[m]
    n_ens = {}                           # ensembles without per-image files: p = 1 (strict Holm)
    for fn, prop in FAMILIES:            # one Holm family per proposed method, members as in comparisons.csv
        P, rows = get(prop), [r for r in allrows if r['proposed'] == prop]
        n_ens[fn] = sum(r['baseline'].startswith(('ens:', 'foldens:')) for r in rows)
        for r in rows:
            if r["baseline"].startswith(("ens:", "foldens:")):
                continue
            B = get(r['baseline'])
            if B is None:
                print(f'FAILED: runs of {r["baseline"]} missing')
                bad += 1
                continue
            s = r['set']
            ids = distinct if s == 'unseen_pooled' else [i for i in in_set if (i.split('/')[0] not in UNSEEN if s == 'seen_pooled' else i.split('/')[0] == s)]
            add(fn, f'{prop}-{r["baseline"]}', P, B, ids, s)
            d = fam[fn][-1][2]
            if len(d) != int(r['n']) or abs(d.mean() - float(r['mean_diff'])) > 1e-6:
                print(f'FAILED: {r["baseline"]} {s}: n {len(d)} / {r["n"]}, mean {d.mean():.6f} / {r["mean_diff"]}')
                bad += 1
    for m in ('pvt_fpn', 'polyppvt_b2', 'segformer_b2', 'pranet_r2n'):
        add('recipe', f'{m}_B-{m}_base', load(f'{m}_B', 'results', n_runs=5), load(f'{m}_base', 'results', n_runs=5), distinct)
    F = {m: load(m, 'results_full', True, 3) for m in (FINAL, 'ugf_b4vbt4msBc', 'polyppvt_b2_base', 'polyppvt_b2_msBc')}
    add('recipe', 'full_polyppvt_b2_msBc-full_polyppvt_b2_base', F['polyppvt_b2_msBc'], F['polyppvt_b2_base'], distinct)
    for o in (FINAL, 'ugf_b4vbt4msBc'):
        for c in ('polyppvt_b2_base', 'polyppvt_b2_msBc'):
            add('full', f'full_{o}-full_{c}', F[o], F[c], distinct)
    R = {m: load(m, 'results_rev_full', True, 3) for m in ('ugf_t4base', 'ugf_t4B', 'ugf_t4msBc', 'polyppvt_b2_B')}
    if all(R.values()):
        add('A', 'all images, standard recipe: DinoFuse-PolypPVT', R['ugf_t4base'], F['polyppvt_b2_base'], distinct)
        add('A', 'all images, mixing only: DinoFuse-PolypPVT', R['ugf_t4B'], R['polyppvt_b2_B'], distinct)
        add('A', 'all images, full recipe: DinoFuse-PolypPVT', R['ugf_t4msBc'], F['polyppvt_b2_msBc'], distinct)
    else:
        print('NOTE: family A skipped, runs missing')
    C = {m: load(f'polyppvt_b2_{m}', 'results_rev' if m in ('strong', 'Bsame') else 'results', n_runs=5) for m in ('base', 'B', 'strong', 'Bsame')}
    if all(C.values()):
        for x, y in (('B', 'strong'), ('B', 'Bsame'), ('strong', 'base'), ('Bsame', 'base')):
            add('B', f'polyppvt_b2_{x}-polyppvt_b2_{y}', C[x], C[y], distinct)
    else:
        print('NOTE: family B skipped, runs missing')

    out = []
    for fn, tests in fam.items():
        rec = []
        for name, s, d, ids in tests:
            r = dict(family=fn, test=name, set=s, n=len(d), mean_diff=d.mean())
            for g in ('image', 'cautious', 'fine'):
                l = [i if g == 'image' or i not in lab else lab[i][g] for i in ids]
                S, c = sums(d, l)
                lo, hi = boot_ci(S, c)
                r.update({f'{g}_units': len(S), f'{g}_ci_lo': lo, f'{g}_ci_hi': hi, f'{g}_p': perm_p(S)})
            rec.append(r)
        for g in ('image', 'cautious', 'fine'):
            for r, q in zip(rec, holm([r[f'{g}_p'] for r in rec] + [1.0] * n_ens.get(fn, 0))):
                r[f'{g}_holm'] = q
        out += rec
        print(f'\n[FAMILY {fn}] {len(rec)} tests{f" + {n_ens[fn]} ensemble tests counted as p = 1" if n_ens.get(fn) else ""} (unseen pooled shown)')
        for r in rec:
            if r['set'] == 'unseen_pooled':
                print(f'  {r["test"]:58s} {100 * r["mean_diff"]:+5.1f} pt | ' + ' | '.join(
                    f'{g} n {r[f"{g}_units"]} [{100 * r[f"{g}_ci_lo"]:+.1f}, {100 * r[f"{g}_ci_hi"]:+.1f}] p {r[f"{g}_p"]:.4f} Holm {r[f"{g}_holm"]:.4f}'
                    for g in ('image', 'cautious', 'fine')))
    with open(os.path.join(ROOT, 'tables', 'cluster_tests.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    if bad:
        sys.exit(f'FAILED: {bad} problems')


if __name__ == '__main__':
    main()
