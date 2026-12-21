"""
All result figures from results/ (CPU only).

Every panel is saved on its own (PNG 600 dpi + vector PDF, utils/paper_style.py), then combined figures are built
from the same data, so each piece stays usable on its own. Run names: ps_<model>_<tag>_f<fold>_s<seed>;
"method" = <model>_<tag> (folds are aggregated).

  figures/curves/<run>/fig_curves_<run>_{loss,dice,lr,combined}     per run: train / val loss, val Dice / IoU, lr
  figures/folds/fig_folds_<method>_{valdice,trainloss,combined}      the 5 folds of one method
  figures/test/fig_test_<set>.{png,pdf} + fig_test_combined          mean Dice +- SD over folds per test set
  figures/fig_size_dice_<group>                                      Dice vs polyp size (unseen / seen images)
  figures/fig_speed_accuracy                                         unseen mean Dice vs FPS (marker = params)
  figures/qualitative/<image>/<method>.png + fig_qual_combined        error maps (TP blue, FP orange, FN purple)
  figures/gate/<image>/<method>_{image,local,global,gate,fused}.png + fig_gate_combined  (UGF runs)
"""
import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import SHORT, TEST_SETS, UNSEEN_SETS, test_rows  # noqa: E402
from utils import paper_style as ps  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (Agg set in paper_style)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def collect(results, debug_prefix=''):
    runs = []
    for p in sorted(glob.glob(os.path.join(results, '*', 'test_results.json'))):
        d = os.path.dirname(p)
        name = os.path.basename(d)
        if (debug_prefix and not name.startswith(debug_prefix)) or (not debug_prefix and name.startswith(('smoke', 'debug'))):
            continue
        if name.startswith('ens_'):   # ensemble_eval outputs (no model / tag keys)
            continue
        with open(p) as f:
            r = json.load(f)
        if str(r.get('tag', '')).endswith('512'):   # 512-px runs: only in tables/resolution.tex (make_tables.py)
            continue
        r['dir'] = d
        r['method'] = f'{r["model"]}_{r["tag"]}'
        runs.append(r)
    return runs


def fig_curves(run, out):
    h = read_csv(os.path.join(run['dir'], 'history.csv')) if os.path.isfile(os.path.join(run['dir'], 'history.csv')) else []
    if not h:
        return
    ep = np.array([int(r['epoch']) for r in h])
    g = lambda k: np.array([float(r[k]) for r in h])  # noqa: E731
    best = int(run.get('best_epoch') or ep[np.argmax(g('val_dice'))])
    od = os.path.join(out, 'curves', run['experiment'])
    W = ps.WIDTH['single']

    def loss(ax):
        ax.plot(ep, g('train_loss'), color=ps.OI['blue'], lw=1, label='train')
        ax.plot(ep, g('val_loss'), color=ps.OI['orange'], lw=1, label='val')
        ax.axvline(best, color='grey', lw=0.6, ls='--')
        ax.set_xlabel('epoch'); ax.set_ylabel('loss'); ax.legend(frameon=False)

    def dice(ax):
        ax.plot(ep, g('val_dice'), color=ps.OI['green'], lw=1, label='val Dice')
        ax.plot(ep, g('val_iou'), color=ps.OI['purple'], lw=1, label='val IoU')
        ax.axvline(best, color='grey', lw=0.6, ls='--')
        ax.set_xlabel('epoch'); ax.set_ylabel('score'); ax.legend(frameon=False)

    def lr(ax):
        ax.plot(ep, g('lr'), color='black', lw=1)
        ax.set_xlabel('epoch'); ax.set_ylabel('learning rate')
    for nm, fn in (('loss', loss), ('dice', dice), ('lr', lr)):
        fig, ax = plt.subplots(figsize=(W, W * 0.7))
        fn(ax)
        ps.save(fig, od, f'curves_{run["experiment"]}_{nm}')
    fig, axs = plt.subplots(1, 3, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] * 0.28))
    for k, fn in enumerate((loss, dice, lr)):
        fn(axs[k])
        axs[k].set_title(f'({chr(97 + k)})', loc='left')
    fig.tight_layout()
    ps.save(fig, od, f'curves_{run["experiment"]}_combined')


def fig_folds(method, runs, out):
    od = os.path.join(out, 'folds')
    W = ps.WIDTH['single']
    hs = []
    for r in sorted(runs, key=lambda r: r['fold']):
        p = os.path.join(r['dir'], 'history.csv')
        if os.path.isfile(p):
            hs.append((r['fold'], read_csv(p)))
    if not hs:
        return
    cols = [ps.OI[c] for c in ('blue', 'orange', 'green', 'purple', 'vermilion', 'skyblue')]

    def draw(ax, key, ylabel):
        for k, (f, h) in enumerate(hs):
            ax.plot([int(r['epoch']) for r in h], [float(r[key]) for r in h], lw=0.9, color=cols[k % len(cols)],
                    label=f'fold {f}')
        ax.set_xlabel('epoch'); ax.set_ylabel(ylabel); ax.legend(frameon=False, ncol=2)
    for key, yl, nm in (('val_dice', 'val Dice', 'valdice'), ('train_loss', 'train loss', 'trainloss')):
        fig, ax = plt.subplots(figsize=(W, W * 0.7))
        draw(ax, key, yl)
        ps.save(fig, od, f'folds_{method}_{nm}')
    fig, axs = plt.subplots(1, 2, figsize=(ps.WIDTH['onehalf'], ps.WIDTH['onehalf'] * 0.38))
    draw(axs[0], 'train_loss', 'train loss')
    draw(axs[1], 'val_dice', 'val Dice')
    for k in range(2):
        axs[k].set_title(f'({chr(97 + k)})', loc='left')
    fig.tight_layout()
    ps.save(fig, od, f'folds_{method}_combined')


def method_stats(by_method, s, key='dice'):
    out = {}
    for m, rs in by_method.items():
        v = [r['test'][s][key] for r in rs if s in r.get('test', {})]
        if v:
            out[m] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
    return out


def fig_test(by_method, order, out, labels):
    od = os.path.join(out, 'test')

    def draw(ax, s):
        st = method_stats(by_method, s)
        ms = [m for m in order if m in st]
        y = np.arange(len(ms))
        ax.barh(y, [st[m][0] for m in ms], xerr=[st[m][1] for m in ms], color=ps.OI['skyblue'], ecolor='black',
                error_kw=dict(lw=0.6, capsize=1.5))
        ax.set_yticks(y); ax.set_yticklabels([labels.get(m, m) for m in ms])
        lo = min([st[m][0] - st[m][1] for m in ms] or [0])
        ax.set_xlim(max(0, lo - 0.05), 1.0); ax.set_xlabel('mean Dice'); ax.set_title(SHORT[s])
        ax.invert_yaxis()
    for s in TEST_SETS:
        fig, ax = plt.subplots(figsize=(ps.WIDTH['single'], 0.25 * len(order) + 0.6))
        draw(ax, s)
        ps.save(fig, od, f'test_{SHORT[s]}')
    fig, axs = plt.subplots(1, 5, figsize=(ps.WIDTH['double'], 0.22 * len(order) + 0.8), sharey=True)
    for k, s in enumerate(TEST_SETS):
        draw(axs[k], s)
        if k:
            axs[k].tick_params(labelleft=False)
    fig.tight_layout()
    ps.save(fig, od, 'test_combined')


def fig_size(by_method, order, out, labels):
    bins = [0, 0.01, 0.03, 0.06, 0.12, 0.25, 1.01]
    names = ['<1%', '1-3%', '3-6%', '6-12%', '12-25%', '>25%']
    for grp, sets in (('unseen', UNSEEN_SETS), ('seen', ['Kvasir', 'CVC-ClinicDB'])):
        fig, ax = plt.subplots(figsize=(ps.WIDTH['onehalf'], ps.WIDTH['onehalf'] * 0.45))
        counts = None
        for k, m in enumerate([m for m in order if m in by_method]):
            per = defaultdict(list)
            for r in by_method[m]:
                for row in read_csv(os.path.join(r['dir'], 'test_per_image.csv')):
                    if row['set'] in sets:
                        per[row['id']].append((float(row['dice']), float(row['gt_frac'])))
            d = np.array([np.mean([x[0] for x in v]) for v in per.values()])
            a = np.array([v[0][1] for v in per.values()])
            idx = np.digitize(a, bins) - 1
            ax.plot(range(len(names)), [d[idx == b].mean() if (idx == b).any() else np.nan for b in range(len(names))],
                    marker='o', ms=2.5, lw=1, label=labels.get(m, m))
            counts = [(idx == b).sum() for b in range(len(names))]
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([f'{n}\n(n={c})' for n, c in zip(names, counts or [0] * len(names))])
        ax.set_xlabel('polyp area (share of the image)'); ax.set_ylabel('mean Dice')
        ax.legend(frameon=False, fontsize=5.5, ncol=2)
        ps.save(fig, out, f'size_dice_{grp}')


def fig_speed(by_method, order, out, labels):
    fig, ax = plt.subplots(figsize=(ps.WIDTH['single'], ps.WIDTH['single'] * 0.8))
    for m in [m for m in order if m in by_method]:
        rs = by_method[m]
        cx = [r.get('complexity', {}) for r in rs if r.get('complexity', {}).get('fps_fp32')]
        if not cx:
            continue
        fps = np.mean([c['fps_fp32'] for c in cx])
        par = np.mean([c['params_m'] for c in cx])
        d = np.mean([r['unseen_mean_dice'] for r in rs])
        ax.scatter(fps, d, s=8 + par, alpha=0.7, color=ps.OI['blue'])
        ax.annotate(labels.get(m, m), (fps, d), fontsize=5, xytext=(2, 2), textcoords='offset points')
    ax.set_xlabel('FPS (batch 1, 352 px, fp32)'); ax.set_ylabel('unseen mean Dice')
    ps.save(fig, out, 'speed_accuracy')


def load_probs(run, sets):
    z = np.load(os.path.join(run['dir'], 'probs.npz'))
    out = {}
    for s in sets:
        if f'{s}__ids' in z:
            ids = list(z[f'{s}__ids'])
            for k in ('probs', 'gate', 'pL', 'pG'):
                if f'{s}__{k}' in z:
                    arr = z[f'{s}__{k}']
                    for i, iid in enumerate(ids):
                        out.setdefault(str(iid), {})[k] = arr[i]
    return out


def pick_ids(run, per_set=2):
    rows = [r for r in read_csv(os.path.join(run['dir'], 'test_per_image.csv')) if r['set'] in UNSEEN_SETS]
    ids = []
    for s in UNSEEN_SETS:
        rs = sorted([r for r in rows if r['set'] == s], key=lambda r: float(r['dice']))
        for q in np.linspace(0.75, 0.25, per_set):
            ids.append(rs[int(round(q * (len(rs) - 1)))]['id'])
    return ids


def fig_qualitative(by_method, order, out, labels, ref, fold=0, ids=None):
    from PIL import Image
    runs = {m: next((r for r in by_method[m] if r['fold'] == fold), None) for m in order if m in by_method}
    runs = {m: r for m, r in runs.items() if r is not None}
    if not runs:
        return
    ids = ids or pick_ids(runs.get(ref) or next(iter(runs.values())))
    rows = {r['id']: r for v in test_rows(ROOT).values() for r in v}
    probs = {m: load_probs(r, UNSEEN_SETS + ['Kvasir', 'CVC-ClinicDB']) for m, r in runs.items()}
    od = os.path.join(out, 'qualitative')
    S = 352
    grid = []
    for iid in ids:
        im = np.asarray(Image.open(rows[iid]['img']).convert('RGB').resize((S, S), Image.BILINEAR))
        gt = np.asarray(Image.open(rows[iid]['mask']).convert('L').resize((S, S), Image.NEAREST)) > 127
        pd = os.path.join(od, iid.replace('/', '_'))
        ps.save_panel(im, pd, 'image')
        ps.save_panel(ps.overlay(im, gt, ps.POLYP, 0.5), pd, 'gt')
        cells = [('image', im), ('GT', ps.overlay(im, gt, ps.POLYP, 0.5))]
        for m in runs:
            p = probs[m].get(iid, {}).get('probs')
            if p is None:
                continue
            pr = p >= 128
            o = im.astype(np.float32) / 255
            for mk, col in ((pr & gt, ps.TP), (pr & ~gt, ps.FP), (~pr & gt, ps.FN)):
                o[mk] = 0.4 * o[mk] + 0.6 * np.array(col)
            ps.save_panel(o, pd, m)
            cells.append((labels.get(m, m), o))
        grid.append((iid, cells))
    ncol = max(len(c) for _, c in grid)
    fig, axs = plt.subplots(len(grid), ncol, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / ncol * len(grid)),
                            squeeze=False)
    for r, (iid, cells) in enumerate(grid):
        for c in range(ncol):
            axs[r, c].axis('off')
            if c < len(cells):
                axs[r, c].imshow(cells[c][1])
                if r == 0:
                    axs[r, c].set_title(cells[c][0], fontsize=6)
        axs[r, 0].text(-0.05, 0.5, SHORT[iid.split('/')[0]], transform=axs[r, 0].transAxes, rotation=90,
                       ha='right', va='center', fontsize=6)
    fig.subplots_adjust(wspace=0.02, hspace=0.02)
    ps.save(fig, od, 'qual_combined')


def fig_gate(by_method, out, labels, fold=0, ids=None):
    from PIL import Image
    import matplotlib
    ugf = [m for m, rs in by_method.items() if rs[0]['model'] == 'ugf']
    rows = {r['id']: r for v in test_rows(ROOT).values() for r in v}
    cmap = matplotlib.colormaps['viridis']
    for m in ugf:
        run = next((r for r in by_method[m] if r['fold'] == fold), None)
        if run is None:
            continue
        pr = load_probs(run, UNSEEN_SETS)
        if not any('gate' in v for v in pr.values()):
            continue
        sel = ids or pick_ids(run)
        od = os.path.join(out, 'gate')
        grid = []
        for iid in sel:
            S = 352
            im = np.asarray(Image.open(rows[iid]['img']).convert('RGB').resize((S, S), Image.BILINEAR))
            v = pr[iid]
            cells = [('image', im)] + [(nm, cmap(v[k] / 255.0)[..., :3]) for nm, k in
                                       (('local p', 'pL'), ('global p', 'pG'), ('gate (1 = local)', 'gate'),
                                        ('fused p', 'probs'))]
            pd = os.path.join(od, iid.replace('/', '_'))
            for nm, arr in cells:
                ps.save_panel(arr, pd, f'{m}_{nm.split(" ")[0]}')
            grid.append((iid, cells))
        fig, axs = plt.subplots(len(grid), 5, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / 5 * len(grid)),
                                squeeze=False)
        for r, (iid, cells) in enumerate(grid):
            for c, (nm, arr) in enumerate(cells):
                axs[r, c].imshow(arr)
                axs[r, c].axis('off')
                if r == 0:
                    axs[r, c].set_title(nm, fontsize=6)
        fig.subplots_adjust(wspace=0.02, hspace=0.02)
        ps.save(fig, od, f'gate_{m}_combined')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='results')
    p.add_argument('--out', default='results/figures')
    p.add_argument('--methods', nargs='*', default=None, help='method order (<model>_<tag>); default: all')
    p.add_argument('--labels', nargs='*', default=[], help='method=Display name')
    p.add_argument('--ref', default='', help='method whose fold-0 Dice picks the qualitative images')
    p.add_argument('--debug_prefix', default='', help='code check: use ONLY runs named <prefix>* (e.g. smoke_)')
    p.add_argument('--skip', nargs='*', default=[], help='curves folds test size speed qual gate')
    a = p.parse_args()
    ps.setup()
    runs = collect(os.path.join(ROOT, a.results), a.debug_prefix)
    if not runs:
        sys.exit('[ERROR] no runs with test_results.json')
    by_method = defaultdict(list)
    for r in runs:
        by_method[r['method']].append(r)
    order = a.methods or sorted(by_method, key=lambda m: np.mean([r['unseen_mean_dice'] for r in by_method[m]]))
    labels = dict(x.split('=', 1) for x in a.labels)
    out = os.path.join(ROOT, a.out)
    print(f'[FIG] {len(runs)} runs, methods: {[(m, len(by_method[m])) for m in order]}')
    steps = [('curves', lambda: [fig_curves(r, out) for r in runs]),
             ('folds', lambda: [fig_folds(m, by_method[m], out) for m in order]),
             ('test', lambda: fig_test(by_method, order, out, labels)),
             ('size', lambda: fig_size(by_method, order, out, labels)),
             ('speed', lambda: fig_speed(by_method, order, out, labels)),
             ('qual', lambda: fig_qualitative(by_method, order, out, labels, a.ref)),
             ('gate', lambda: fig_gate(by_method, out, labels))]
    failed = 0
    for nm, fn in steps:
        if nm in a.skip:
            continue
        try:
            fn()
            print(f'[FIG] {nm} OK')
        except Exception as e:      # report, keep going with the other figures
            import traceback
            traceback.print_exc()
            print(f'FAILED: figure step {nm}: {e}')
            failed = 1
    sys.exit(failed)


if __name__ == '__main__':
    main()
