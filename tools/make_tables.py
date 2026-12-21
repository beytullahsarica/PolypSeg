"""
Tables and statistics from results/. Folds are aggregated per method
(<model>_<tag>): mean +- SD over the 5 fold models; per-image values are averaged over folds before paired tests.

  tables/main_results.csv / .tex      (.tex: --main rows; main_results_all.tex: all) per method x test set: Dice, IoU, mDice(thr), Sm, Em, wF, MAE; unseen mean;
                                      params, GFLOPs, FPS
  tables/unique_only.csv              Dice on the test sets without byte-identical copies
  tables/comparisons.csv              proposed vs every other method (incl. control ensembles): per unseen set and
                                      pooled unseen images: mean Dice difference, paired bootstrap 95 % CI (10,000
                                      resamples over images), sign-flip permutation p of the mean difference
                                      (primary, Holm-adjusted) and Wilcoxon signed-rank p (secondary, Holm)
  tables/ensembles.csv                post-hoc controls from probs.npz: average of two methods per fold
                                      (--ens A+B), average of the 5 fold models (--foldens A)
  tables/gate_checks.csv              UGF: Dice with the learned gate vs gate replaced by 0 (global only),
                                      0.5 (average), 1 (local only)
  --ensdir M                          reads results/ens_<M>_tta (tools/ensemble_eval.py: 5 fold models + flip TTA) as
                                      method ens_<M>; ens_* proposed methods are tested only against other
                                      ensembles and their own single model (separate Holm family)
  tables/variants.tex                 --variants: val Dice, unseen Dice, params, FPS (--final in bold)
  tables/resolution.tex / .csv        512 vs 352 px, runs tagged *512 (kept out of all other tables / tests)
  tables/recipe_tests_images.tex, recipe_tests.csv with vs without the recipe, 5 tests, own Holm family
  tables/published.tex                paper/published_results.csv (protocol same / approx) + our single / ensemble
  tables/numbers.tex                  \\res{scope}{method}{stat} values for paper/main.tex (scope = set short name,
                                      unseen, seen, val, all, xai)
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import SEEN_SETS, SHORT, TEST_SETS, UNSEEN_SETS, test_rows  # noqa: E402
from utils.inference import evaluate  # noqa: E402

KEYS = ['dice', 'iou', 'dice_mthr', 'sm', 'em', 'wfm', 'mae']


def collect(results, debug_prefix=''):
    runs = []
    for p in sorted(glob.glob(os.path.join(results, '*', 'test_results.json'))):
        name = os.path.basename(os.path.dirname(p))
        if (debug_prefix and not name.startswith(debug_prefix)) or (not debug_prefix and name.startswith(('smoke', 'debug'))):
            continue
        if name.startswith('ens_'):   # ensemble_eval outputs (read via --ensdir)
            continue
        with open(p) as f:
            r = json.load(f)
        r['dir'] = os.path.dirname(p)
        r['method'] = f'{r["model"]}_{r["tag"]}'
        runs.append(r)
    return runs


def per_image(run):
    with open(os.path.join(run['dir'], 'test_per_image.csv')) as f:
        return {r['id']: float(r['dice']) for r in csv.DictReader(f) if r['set'] != 'val'}


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def perm_p(d, n=100000, seed=0, chunk=10000):
    """Paired sign-flip permutation test of the MEAN difference (two-sided; same quantity as the bootstrap CI).
    n = 100,000; in chunks."""
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    hits = 0
    for k in range(0, n, chunk):
        signs = rng.choice([-1.0, 1.0], size=(min(chunk, n - k), len(d)))
        hits += int(np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-12))
    return float((hits + 1) / (n + 1))


def distinct_images(rows_by_set):
    """One copy of every test image, compared by decoded RGB pixels.
    Returns (in_set: ids distinct inside their own set; pooled: ids distinct over the unseen sets, kept in the order
    UNSEEN_SETS, then file order; pairs: (dropped id, kept id) across sets)."""
    md5 = {}
    for s, rs in rows_by_set.items():
        for r in rs:
            im = Image.open(r['img']).convert('RGB')
            md5[r['id']] = hashlib.md5(str(im.size).encode() + im.tobytes()).hexdigest()
    in_set, pooled, seen_all, pairs = set(), set(), {}, []
    for s in SEEN_SETS + UNSEEN_SETS:
        own = {}
        for r in rows_by_set[s]:
            h = md5[r['id']]
            if h in own:
                continue
            own[h] = r['id']
            in_set.add(r['id'])
            if h in seen_all:
                pairs.append((r['id'], seen_all[h]))
            else:
                seen_all[h] = r['id']
                pooled.add(r['id'])
    return in_set, pooled, pairs


def fmt(m, s, nd=3):
    return f'{m:.{nd}f} $\\pm$ {s:.{nd}f}'


def sgn(v, nd=3):
    return f'${v:+.{nd}f}$'


def fmt_p(p):
    if p < 0.001:
        return '$<0.001$'
    # 4 decimals near the 0.05 line, so 0.0499 is not printed as 0.050
    return f'{p:.4f}' if 0.0445 <= p < 0.0555 else f'{p:.3f}'


def speed_runs():
    """FP32 medians of the two joint measurements (tools/speed_test.py), name -> (first, second)."""
    out = {}
    for f in ('speed_run1_7247728.csv', 'speed_run2_7248206.csv'):
        with open(os.path.join(ROOT, 'results_speed', f), newline='') as fh:
            for r in csv.DictReader(fh):
                out.setdefault(r['name'], []).append(float(r['fp32_median']))
    return out


def speed_name(m):
    """run code -> network name in the speed files; None = this network was not measured there."""
    if m.startswith('ugf_'):
        t = m[4:]
        if t in ('avg', 'const', 'feat'):
            return None
        return ('DinoFuse-L' if t.startswith('b4vb') else 'DinoFuse B4 tuned' if t.startswith('b4t4') else 'DinoFuse B4' if t.startswith('b4')
                else 'DinoFuse' if t.startswith('t4') else 'DinoFuse frozen ViT')
    for k, v in (('unetpp_r34', 'U-Net++'), ('unet_r34', 'U-Net'), ('dlv3p_r50', 'DeepLabV3+'), ('pranet_r2n', 'PraNet'), ('r2n_fpn', 'Res2Net FPN'),
                 ('segformer_b2', 'SegFormer'), ('pvt_fpn', 'PVTv2 FPN'), ('polyppvt_b2', 'Polyp-PVT')):
        if m.startswith(k):
            return v
    return None


def fps_cell(r):
    return f'{r["fps_run1"]:.0f} / {r["fps_run2"]:.0f}' if r['fps_run1'] != '' else '--'


def tex_esc(s):
    return s.replace('\\', '').replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#')


def short_exp(e):
    """ps_ugf_t4Bc_f0_s0 -> ugf_t4Bc"""
    e = e[3:] if e.startswith('ps_') else e
    parts = e.split('_')
    while len(parts) > 1 and (parts[-1][:1] in 'fs') and parts[-1][1:].isdigit():
        parts.pop()
    return '_'.join(parts)


PRETTY = {'unet_r34_base': 'U-Net (ResNet-34)', 'unetpp_r34_base': 'U-Net++ (ResNet-34)',
          'dlv3p_r50_base': 'DeepLabV3+ (ResNet-50)', 'segformer_b2_base': 'SegFormer (MiT-B2)',
          'pranet_r2n_base': 'PraNet (Res2Net-50)', 'polyppvt_b2_base': 'Polyp-PVT (PVTv2-B2)',
          'pvt_fpn_base': 'PVTv2-B2 FPN (local branch)', 'r2n_fpn_base': 'Res2Net-50 FPN',
          'polyppvt_b2_msBc': 'Polyp-PVT + our recipe', 'ugf_t4Bc': '\\textbf{\\modelname}'}

READABLE = {   # Table S1: readable names instead of run codes; main-table names stay in PRETTY
    'fbd_a0': 'Frozen DINOv3 S+ + light decoder', 'fbd_a1': 'Frozen DINOv3 S+ + decoder + stem',
    'fbd_a2': 'Frozen DINOv3 S+ + decoder + stem + boundary', 'fbd_a2v3b': 'Frozen DINOv3 B + decoder + stem + boundary',
    'fbd_a2v2s': 'Frozen DINOv2 S + decoder + stem + boundary', 'fbd_a2Bc': 'Frozen DINOv3 S+ decoder + mixing + consistency',
    'ugf_avg': 'Two branches, fixed average', 'ugf_const': 'Two branches, learned constant weight',
    'ugf_feat': 'Two branches, gate from features', 'ugf_unc': 'Two branches, gate with uncertainty',
    'ugf_uncBc': 'Two branches + mixing + consistency', 'ugf_msBc': 'Two branches + mixing + consistency + multi-scale',
    'ugf_b4Bc': 'PVTv2-B4 local branch + mixing + consistency', 'ugf_b4t4msBc': 'PVTv2-B4 + tuned DINOv3 + full recipe',
    'ugf_b4vbt4msBc': '\\modelname-L (PVTv2-B4 + DINOv3 B, full recipe)',
    'ugf_t4base': '\\modelname, standard recipe', 'ugf_t4B': '\\modelname, mixing only', 'ugf_t4msBc': '\\modelname, full recipe'}
for _a, _n in (('pranet_r2n', 'PraNet'), ('segformer_b2', 'SegFormer'), ('pvt_fpn', 'PVTv2-B2 FPN'), ('polyppvt_b2', 'Polyp-PVT')):
    READABLE.update({f'{_a}_B': f'{_n} + mixing', f'{_a}_Bc': f'{_n} + mixing + consistency'})
READABLE.update({'polyppvt_b2_strong': 'Polyp-PVT + strong colour jitter', 'polyppvt_b2_Bsame': 'Polyp-PVT + same-centre mixing'})

VARIANT_LABEL = {'ugf_uncBc': 'Base (PVTv2-B2 + DINOv3 ViT-S+/16)', 'ugf_msBc': '+ multi-scale training',
                 'ugf_t4Bc': '+ tune last 4 DINOv3 blocks', 'ugf_b4Bc': 'PVTv2-B4 local branch',
                 'ugf_b4t4msBc': 'PVTv2-B4 + tune + multi-scale',
                 'ugf_b4vbt4msBc': 'PVTv2-B4 + DINOv3 ViT-B/16 + tune + multi-scale'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='results')
    p.add_argument('--out', default='tables')
    p.add_argument('--proposed', nargs='*', default=[], help='methods tested against all others')
    p.add_argument('--ens', nargs='*', default=[], help='post-hoc average controls, e.g. pvt_fpn_base+fbd_base')
    p.add_argument('--foldens', nargs='*', default=[], help='average of the fold models of a method')
    p.add_argument('--ensdir', nargs='*', default=[], help='methods with results/ens_<m>_tta (ensemble_eval.py --tta)')
    p.add_argument('--main', nargs='*', default=[], help='rows of main_results.tex (all methods -> main_results_all.tex)')
    p.add_argument('--variants', nargs='*', default=[], help='rows of tables/variants.tex')
    p.add_argument('--final', default='', help='final configuration (bold in variants.tex; "ours" in published.tex)')
    p.add_argument('--min_fps', type=float, default=25.0, help='final = best val Dice with FPS >= this')
    p.add_argument('--published', default='paper/published_results.csv')
    p.add_argument('--full_dir', default='results_full', help='full-data runs; skipped if missing')
    p.add_argument('--final_large', default='ugf_b4vbt4msBc', help='DinoFuse-L (pre-declared large variant; full-data rows + tests)')
    p.add_argument('--xai', default='', help='xai_summary.csv of tools/explain.py (numbers.tex scope xai)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--debug_prefix', default='', help='code check: use ONLY runs named <prefix>* (e.g. smoke_)')
    a = p.parse_args()
    NUM = {}   # (scope, method, stat) -> text for tables/numbers.tex

    def put(scope, method, stat, val):
        NUM[(scope, method, stat)] = val

    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    runs = collect(os.path.join(ROOT, a.results), a.debug_prefix)
    if not runs:
        sys.exit('[ERROR] no finished runs (test_results.json) in ' + a.results)
    by = defaultdict(list)
    for r in runs:
        by[r['method']].append(r)
    # 512-px runs: own table only, never in the main tables, tests or Holm families
    by512 = {m: by.pop(m) for m in [m for m in by if m.endswith('512')]}
    if not by:
        sys.exit('[ERROR] only 512-px runs found')
    print(f'[TAB] methods: {[(m, sorted(r["fold"] for r in rs)) for m, rs in sorted(by.items())]}')

    # ---------------------------------------------------------------- main table
    rows, tex = [], []
    order = sorted(by, key=lambda m: np.mean([r['unseen_mean_dice'] for r in by[m]]))
    speeds = speed_runs()
    for m in order:
        rs = by[m]
        row = dict(method=m, n_folds=len(rs), folds=' '.join(str(r['fold']) for r in sorted(rs, key=lambda r: r['fold'])))
        for s in TEST_SETS:
            for k in KEYS:
                v = [r['test'][s][k] for r in rs]
                row[f'{SHORT[s]}_{k}'] = float(np.mean(v))
                row[f'{SHORT[s]}_{k}_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        v = [r['unseen_mean_dice'] for r in rs]
        row['unseen_mean_dice'], row['unseen_mean_dice_sd'] = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        v = [r['seen_mean_dice'] for r in rs]
        row['seen_mean_dice'] = float(np.mean(v))
        v = [r['val']['dice'] for r in rs if r.get('val')]
        row['val_dice'] = float(np.mean(v)) if v else ''
        row['val_dice_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        cx = [r.get('complexity', {}) for r in rs if r.get('complexity')]
        for k in ('params_m', 'gflops', 'fps_fp32', 'fps_fp16'):
            vals = [c[k] for c in cx if c.get(k) is not None]
            row[k] = float(np.mean(vals)) if vals else ''
        row['fps_run1'], row['fps_run2'] = speeds.get(speed_name(m), ('', ''))
        rows.append(row)
        tex.append((m, row))
    with open(os.path.join(out, 'main_results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    head = ('% generated by tools/make_tables.py: mean Dice +- SD over 5 folds\n\\begin{tabular}{l' + 'c' * 8 +
                '}\n\\toprule\nMethod & ' + ' & '.join(SHORT[s] for s in TEST_SETS) +
                ' & Unseen mean & Params (M) & FPS \\\\\n\\midrule\n')
    dcols = [f'{SHORT[s]}_dice' for s in TEST_SETS] + ['unseen_mean_dice']

    def render(sel):
        """Rows of one table; in each Dice column the best value (3 decimals, ties included) is bold and the second
        best underlined, ranked within this table only."""
        rank = {}
        for c in dcols:
            vals = sorted({round(r[c], 3) for _, r in sel}, reverse=True)
            rank[c] = vals[:2]
        lines = []
        for m_, r in sel:
            cells = []
            for c in dcols:
                txt = fmt(r[c], r[c + '_sd'])
                v = round(r[c], 3)
                if v == rank[c][0]:
                    txt = f'\\textbf{{{txt}}}'
                elif len(rank[c]) > 1 and v == rank[c][1]:
                    txt = f'\\underline{{{txt}}}'
                cells.append(txt)
            lines.append(' & '.join([PRETTY.get(m_) or READABLE.get(m_) or m_.replace('_', '\\_')] + cells
                                    + [f'{r["params_m"]:.1f}' if r['params_m'] != '' else '-',
                                       fps_cell(r)]) + ' \\\\')
        return lines

    main_set = set(a.main) if a.main else None
    for fn, sel in (('main_results.tex', [(m_, r) for m_, r in tex if main_set is None or m_ in main_set]),
                    ('main_results_all.tex', tex)):
        with open(os.path.join(out, fn), 'w') as f:
            f.write(head.replace('over 5 folds', 'over 5 folds; best per column bold, second underlined')
                    + '\n'.join(render(sel)) + '\n\\bottomrule\n\\end{tabular}\n')
    if main_set:
        miss = main_set - {m_ for m_, _ in tex}
        print(f'[TAB] main table: {len(main_set) - len(miss)} methods' + (f'; FAILED: missing {sorted(miss)}' if miss else ''))
    for r in rows:
        m = r['method']
        for s in TEST_SETS:
            put(SHORT[s], m, 'dice', f'{r[f"{SHORT[s]}_dice"]:.3f}')
            put(SHORT[s], m, 'sd', f'{r[f"{SHORT[s]}_dice_sd"]:.3f}')
            put(SHORT[s], m, 'iou', f'{r[f"{SHORT[s]}_iou"]:.3f}')
        put('unseen', m, 'dice', f'{r["unseen_mean_dice"]:.3f}')
        put('unseen', m, 'sd', f'{r["unseen_mean_dice_sd"]:.3f}')
        put('seen', m, 'dice', f'{r["seen_mean_dice"]:.3f}')
        if r['val_dice'] != '':
            put('val', m, 'dice', f'{r["val_dice"]:.3f}')
        for k, nd in (('params_m', 1), ('gflops', 0), ('fps_fp32', 0), ('fps_fp16', 0)):
            if r[k] != '':
                put('all', m, k.replace('_m', '').replace('_', ''), f'{r[k]:.{nd}f}')
        print(f'[TAB] {r["method"]:28s} folds {r["n_folds"]} unseen {r["unseen_mean_dice"]:.4f} +- '
              f'{r["unseen_mean_dice_sd"]:.4f} | ' + ' '.join(f'{SHORT[s]} {r[f"{SHORT[s]}_dice"]:.3f}' for s in TEST_SETS))

    # ---------------------------------------------------------------- distinct test images
    trows = test_rows(ROOT)
    if UNSEEN_SETS != ['CVC-ColonDB', 'ETIS-LaribPolypDB', 'CVC-300']:
        sys.exit(f'FAILED: unseen set order {UNSEEN_SETS} differs from the distinct-image list')
    in_set, distinct, pairs = distinct_images(trows)
    mask_of = {r['id']: r['mask'] for v in trows.values() for r in v}
    agree = []
    for i, j in pairs:
        x, y = (np.asarray(Image.open(mask_of[q]).convert('L')) > 127 for q in (i, j))
        agree.append(2.0 * np.logical_and(x, y).sum() / max(1, x.sum() + y.sum()))
    n_std = sum(len(trows[s]) for s in UNSEEN_SETS)
    n_dis = sum(r['id'] in distinct for s in UNSEEN_SETS for r in trows[s])
    c300 = [(i, j) for i, j in pairs if i.startswith('CVC-300/')]
    print(f'[DISTINCT] unseen {n_std} images -> {n_dis} distinct; cross-set copies {len(pairs)} (CVC-300: {len(c300)}); '
          + ', '.join(f'{SHORT[s]} {sum(r["id"] in in_set for r in trows[s])}/{len(trows[s])} in set, '
                      f'{sum(r["id"] in distinct for r in trows[s])} pooled' for s in TEST_SETS))
    if agree:
        print(f'[DISTINCT] mask agreement of cross-set copies: Dice mean {np.mean(agree):.4f} min {np.min(agree):.4f}, '
              f'identical {sum(v == 1.0 for v in agree)}/{len(agree)}')
        put('data', 'masks', 'dicemean', f'{np.mean(agree):.3f}')
        put('data', 'masks', 'dicemin', f'{np.min(agree):.3f}')
        put('data', 'masks', 'identical', str(sum(v == 1.0 for v in agree)))
    put('data', 'unseen', 'n', str(n_std))
    put('data', 'distinct', 'n', str(n_dis))
    put('data', 'distinct', 'copies', str(n_std - n_dis))
    for s in UNSEEN_SETS:
        put('data', 'inset', SHORT[s].replace('-', ''), str(sum(r['id'] in in_set for r in trows[s])))
        put('data', 'pooled', SHORT[s].replace('-', ''), str(sum(r['id'] in distinct for r in trows[s])))
    with open(os.path.join(out, 'distinct_unseen.json'), 'w') as f:
        json.dump(dict(note='one copy of every unseen test image (decoded RGB pixels)',
                       ids=[r['id'] for s in UNSEEN_SETS for r in trows[s] if r['id'] in distinct],
                       cross_set_copies=pairs), f, indent=1)

    # ---------------------------------------------------------------- unique-only
    with open(os.path.join(out, 'unique_only.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method'] + [f'{SHORT[s]}_dice_unique' for s in TEST_SETS] + [f'{SHORT[s]}_n_unique' for s in TEST_SETS])
        for m in order:
            rs = by[m]
            if all('unique' in r['test'][s] for r in rs for s in TEST_SETS):
                w.writerow([m] + [f'{np.mean([r["test"][s]["unique"]["dice"] for r in rs]):.4f}' for s in TEST_SETS]
                           + [rs[0]['test'][s]['unique']['n'] for s in TEST_SETS])
                two = np.mean([np.mean([r['test'][s]['unique']['dice'] for r in rs]) for s in UNSEEN_SETS[:2]])
                put('unseen', m, 'twosource', f'{two:.3f}')   # ColonDB + ETIS, distinct images

    # ---------------------------------------------------------------- per-image (fold-averaged) dice
    img = {m: defaultdict(list) for m in by}
    for m, rs in by.items():
        for r in rs:
            for k, v in per_image(r).items():
                img[m][k].append(v)
    pid = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in img.items()}

    # ---------------------------------------------------------------- post-hoc ensembles
    gts = {r['id']: r for v in test_rows(ROOT).values() for r in v}
    ens_rows = []
    pool = ProcessPoolExecutor(a.workers) if (a.ens or a.foldens) else None

    def gt_of(i):
        return np.asarray(Image.open(gts[i]['mask']).convert('L')) > 127

    def run_probs(r):
        z = np.load(os.path.join(r['dir'], 'probs.npz'))
        return {s: (list(z[f'{s}__ids']), z[f'{s}__probs']) for s in TEST_SETS}

    def eval_avg(prob_sets):
        res = {}
        for s in TEST_SETS:
            ids = prob_sets[0][s][0]
            for ps_ in prob_sets[1:]:
                if ps_[s][0] != ids:
                    raise ValueError(f'id order differs in {s}')
            avg = np.mean([ps_[s][1].astype(np.float32) for ps_ in prob_sets], 0).round().astype(np.uint8)
            rr = evaluate(list(avg), [gt_of(i) for i in ids], pool, full=False)
            res[s] = dict(zip(ids, [x['dice'] for x in rr]))
        return res

    for spec in a.ens:
        A, B = spec.split('+')
        fa = {r['fold']: r for r in by.get(A, [])}
        fb = {r['fold']: r for r in by.get(B, [])}
        folds = sorted(set(fa) & set(fb))
        if not folds:
            print(f'FAILED: ensemble {spec}: no common folds')
            continue
        name = f'ens:{spec}'
        per_fold = []
        for f in folds:
            per_fold.append(eval_avg([run_probs(fa[f]), run_probs(fb[f])]))
        pid[name] = {i: float(np.mean([pf[s][i] for pf in per_fold])) for s in TEST_SETS for i in per_fold[0][s]}
        ens_rows.append(dict(method=name, folds=len(folds), **{
            f'{SHORT[s]}_dice': float(np.mean([np.mean(list(pf[s].values())) for pf in per_fold])) for s in TEST_SETS},
            unseen_mean_dice=float(np.mean([np.mean([np.mean(list(pf[s].values())) for s in UNSEEN_SETS]) for pf in per_fold]))))
    for m in a.foldens:
        rs = by.get(m, [])
        if len(rs) < 2:
            continue
        res = eval_avg([run_probs(r) for r in rs])
        pid[f'foldens:{m}'] = {i: d for s in TEST_SETS for i, d in res[s].items()}
        ens_rows.append(dict(method=f'foldens:{m}', folds=len(rs),
                             **{f'{SHORT[s]}_dice': float(np.mean(list(res[s].values()))) for s in TEST_SETS},
                             unseen_mean_dice=float(np.mean([np.mean(list(res[s].values())) for s in UNSEEN_SETS]))))
    for m in a.ensdir:
        d = os.path.join(ROOT, a.results, f'ens_{m}_tta')
        if not os.path.isfile(os.path.join(d, 'test_results.json')):
            print(f'FAILED: --ensdir {m}: no {d}/test_results.json')
            continue
        with open(os.path.join(d, 'test_results.json')) as f:
            er = json.load(f)
        name = f'ens_{m}'
        pid[name] = per_image(dict(dir=d))
        row = dict(method=name, folds=len(er['members']),
                   **{f'{SHORT[s]}_dice': float(er['test'][s]['dice']) for s in TEST_SETS},
                   unseen_mean_dice=float(er['unseen_mean_dice']))
        if ens_rows and list(row) != list(ens_rows[0]):
            print(f'FAILED: --ensdir {m}: row keys differ from ensembles.csv')
            continue
        ens_rows.append(row)
        for s in TEST_SETS:
            for k in ('dice', 'iou', 'sm', 'em', 'wfm', 'mae'):
                put(SHORT[s], name, k, f'{er["test"][s][k]:.3f}')
        put('unseen', name, 'dice', f'{er["unseen_mean_dice"]:.3f}')
        put('seen', name, 'dice', f'{er["seen_mean_dice"]:.3f}')
        put('unseen', name, 'members', f'{er["members_tta_unseen_mean"]:.3f}')   # fold models alone, with TTA
        put('unseen', name, 'gain', sgn(er['unseen_mean_dice'] - er['members_tta_unseen_mean']))
        print(f'[ENSDIR] {name}: {len(pid[name])} images, unseen {er["unseen_mean_dice"]:.4f}')
    if pool:
        pool.shutdown()
    if ens_rows:
        with open(os.path.join(out, 'ensembles.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(ens_rows[0].keys()))
            w.writeheader()
            w.writerows(ens_rows)
        for r in ens_rows:
            print(f'[ENS] {r["method"]:40s} unseen {r["unseen_mean_dice"]:.4f}')

    # ---------------------------------------------------------------- paired comparisons
    sets_of = {i.split('/')[0] for m in pid for i in pid[m]}
    comp, comp_std = [], []
    for P in a.proposed:
        if P not in pid:
            print(f'FAILED: proposed method {P} has no runs')
            continue
        block, block_std = [], []
        if P.startswith('ens_'):   # ensembles: own family (other ensembles + its own single model)
            bases = [m for m in pid if m != P and (m.startswith(('ens_', 'foldens:')) or m == P[4:])]
        else:
            bases = [m for m in pid if m != P and not m.startswith('ens_')]
        for B in bases:
            for s in UNSEEN_SETS + ['unseen_pooled', 'seen_pooled']:
                sel = UNSEEN_SETS if s == 'unseen_pooled' else SEEN_SETS if s == 'seen_pooled' else [s]
                ids = sorted(i for i in pid[P] if i.split('/')[0] in sel and i in pid[B])
                if len(ids) < 5:
                    continue
                # primary: distinct images only; standard: all images of the test sets (supplement)
                keep = distinct if s == 'unseen_pooled' else in_set
                for ids_, blk in ((ids if a.debug_prefix else [i for i in ids if i in keep], block), (ids, block_std)):
                    d = np.array([pid[P][i] - pid[B][i] for i in ids_])
                    lo, hi = boot_ci(d)
                    try:
                        pv = float(stats.wilcoxon(d, zero_method='pratt').pvalue) if np.any(d != 0) else 1.0
                    except ValueError:
                        pv = 1.0
                    blk.append(dict(proposed=P, baseline=B, set=s, n=len(ids_), mean_diff=float(d.mean()), ci_lo=lo,
                                    ci_hi=hi, perm_p=perm_p(d), wilcoxon_p=pv, wins=int((d > 0).sum()),
                                    losses=int((d < 0).sum())))
        for blk, dst in ((block, comp), (block_std, comp_std)):
            if blk:
                adj = holm(np.array([b["perm_p"] for b in blk]))
                adj_w = holm(np.array([b["wilcoxon_p"] for b in blk]))
                for b, q, qw in zip(blk, adj, adj_w):
                    b["holm_p"] = float(q)
                    b["holm_p_wilcoxon"] = float(qw)
                dst += blk
    if comp:
        for fn, cc in (('comparisons.csv', comp), ('comparisons_standard.csv', comp_std)):
            with open(os.path.join(out, fn), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(cc[0].keys()))
                w.writeheader()
                w.writerows(cc)
        st_rows = []
        for b, c in zip(comp, comp_std):
            sc = 'unseen' if b['set'] == 'unseen_pooled' else 'seen' if b['set'] == 'seen_pooled' else SHORT[b['set']]
            k = f'{c["proposed"]}-{c["baseline"]}'
            put(sc, k, 'stdpt', sgn(100 * c['mean_diff'], 1))
            put(sc, k, 'stdci', f'[{sgn(c["ci_lo"])}, {sgn(c["ci_hi"])}]')
            put(sc, k, 'stdp', fmt_p(c['holm_p']))
            if (b['holm_p'] < 0.05) != (c['holm_p'] < 0.05):
                print(f'[DISTINCT] SIGNIFICANCE CHANGED: {k} {b["set"]}: Holm p {c["holm_p"]:.4g} (n {c["n"]}) -> '
                      f'{b["holm_p"]:.4g} (n {b["n"]})')
            if b['set'] == 'unseen_pooled' and b['proposed'] == a.final and b['baseline'] in (a.main or []):
                st_rows.append((b, c))
        if st_rows:
            st_rows.sort(key=lambda x: -x[0]['mean_diff'])

            def cells(b):
                return [sgn(100 * b['mean_diff'], 1), f'[{sgn(100 * b["ci_lo"], 1)}, {sgn(100 * b["ci_hi"], 1)}]', fmt_p(b['holm_p'])]
            with open(os.path.join(out, 'distinct_vs_standard.tex'), 'w') as f:
                f.write('% generated by tools/make_tables.py: final model minus comparator, Dice points, pooled unseen images\n'
                        '\\begin{tabular}{lcccccc}\n\\toprule\n & '
                        f'\\multicolumn{{3}}{{c}}{{Distinct images ($n={st_rows[0][0]["n"]}$)}} & '
                        f'\\multicolumn{{3}}{{c}}{{All test files ($n={st_rows[0][1]["n"]}$)}} \\\\\n'
                        '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nComparator & Difference & 95\\% CI & Holm $p$ & '
                        'Difference & 95\\% CI & Holm $p$ \\\\\n\\midrule\n'
                        + '\n'.join(' & '.join([PRETTY.get(b['baseline'], tex_esc(b['baseline']))] + cells(b) + cells(c)) + ' \\\\'
                                    for b, c in st_rows) + '\n\\bottomrule\n\\end{tabular}\n')
            print(f'[DISTINCT] distinct_vs_standard.tex {len(st_rows)} rows')
        for b in comp:
            sc = 'unseen' if b['set'] == 'unseen_pooled' else 'seen' if b['set'] == 'seen_pooled' else SHORT[b['set']]
            k = f'{b["proposed"]}-{b["baseline"]}'
            put(sc, k, 'diff', sgn(b['mean_diff']))
            put(sc, k, 'pt', sgn(100 * b['mean_diff'], 1))
            put(sc, k, 'ci', f'[{sgn(b["ci_lo"])}, {sgn(b["ci_hi"])}]')
            put(sc, k, 'p', fmt_p(b['holm_p']))
            put(sc, k, 'pw', fmt_p(b['holm_p_wilcoxon']))
            put(sc, k, 'wins', str(b['wins']))
            put(sc, k, 'losses', str(b['losses']))
            put(sc, k, 'n', str(b['n']))
            if b['set'] == 'unseen_pooled':
                print(f'[CMP] {b["proposed"]} vs {b["baseline"]:40s} unseen pooled diff {b["mean_diff"]:+.4f} '
                      f'CI [{b["ci_lo"]:+.4f}, {b["ci_hi"]:+.4f}] perm Holm p {b["holm_p"]:.2g} (Wilcoxon Holm p {b["holm_p_wilcoxon"]:.2g})')

    # ---------------------------------------------------------------- gate checks
    g_rows = []
    for m, rs in by.items():
        rs = [r for r in rs if r['model'] == 'ugf' and 'gate_override' in r['test'][UNSEEN_SETS[0]]]
        if not rs:
            continue
        for s in TEST_SETS:
            row = dict(method=m, set=SHORT[s], learned=float(np.mean([r['test'][s]['dice'] for r in rs])),
                       gate_mean=float(np.mean([r['test'][s].get('gate_mean', np.nan) for r in rs])))
            for v in ('0.0', '0.5', '1.0'):
                row[f'gate_{v}'] = float(np.mean([r['test'][s]['gate_override'][v]['dice'] for r in rs]))
            g_rows.append(row)
    if g_rows:
        with open(os.path.join(out, 'gate_checks.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(g_rows[0].keys()))
            w.writeheader()
            w.writerows(g_rows)
        for m in {g['method'] for g in g_rows}:
            us = [g for g in g_rows if g['method'] == m and g['set'] in [SHORT[s] for s in UNSEEN_SETS]]
            if len(us) == len(UNSEEN_SETS):
                learned = np.mean([g['learned'] for g in us])
                for v, nm in (('0.0', 'gate0'), ('0.5', 'gate05'), ('1.0', 'gate1')):
                    put('unseen', f'{m}-{nm}', 'dice', f'{np.mean([g[f"gate_{v}"] for g in us]):.3f}')
                    put('unseen', f'{m}-{nm}', 'diff', sgn(np.mean([g[f"gate_{v}"] for g in us]) - learned))
                put('unseen', m, 'gatemean', f'{np.mean([g["gate_mean"] for g in us]):.2f}')

    # ---------------------------------------------------------------- variants
    rowd = {r['method']: r for r in rows}
    if a.variants:
        vt, ok = [], [v for v in a.variants if v in rowd and rowd[v]['val_dice'] != '' and rowd[v]['fps_fp32'] != '']
        rule = max((v for v in ok if rowd[v]['fps_fp32'] >= a.min_fps), key=lambda v: rowd[v]['val_dice'], default='')
        print(f'[VARIANTS] rule (best val Dice, FPS >= {a.min_fps:g}): {rule or "none"} | --final {a.final or "-"}'
              + ('' if rule == a.final else '  NOTE: differs'))
        for v in a.variants:
            lab = tex_esc(VARIANT_LABEL.get(v, v))
            if v not in rowd:
                print(f'[VARIANTS] NOTE: {v} has no finished runs (row shows --)')
                vt.append(f'{lab} & -- & -- & -- & -- \\\\')
                continue
            r = rowd[v]
            cells = [lab + (f' ({r["n_folds"]} folds)' if r['n_folds'] != 5 else ''),
                     fmt(r['val_dice'], r['val_dice_sd']) if r['val_dice'] != '' else '--',
                     fmt(r['unseen_mean_dice'], r['unseen_mean_dice_sd']),
                     f'{r["params_m"]:.1f}' if r['params_m'] != '' else '--',
                     fps_cell(r)]
            if v == a.final:
                cells = [f'\\textbf{{{c}}}' for c in cells]
            vt.append(' & '.join(cells) + ' \\\\')
        with open(os.path.join(out, 'variants.tex'), 'w') as f:
            f.write('% generated by tools/make_tables.py: mean +- SD over 5 folds; FPS fp32, batch 1, 352 px; final in bold\n'
                    '\\begin{tabular}{lcccc}\n\\toprule\nVariant & Val Dice & Unseen Dice & Params (M) & FPS \\\\\n'
                    '\\midrule\n' + '\n'.join(vt) + '\n\\bottomrule\n\\end{tabular}\n')

    # ---------------------------------------------------------------- 512 px vs 352 px
    if by512:
        rcols = ['val_dice'] + [f'{SHORT[s]}_dice' for s in UNSEEN_SETS] + ['unseen_mean_dice']
        rt, rcsv = [], []
        for m in [m for m in ('ugf_t4Bc', 'polyppvt_b2_msBc', 'polyppvt_b2_base') if m in rowd and f'{m}512' in by512]:
            rs = by512[f'{m}512']
            for r in rs:
                with open(os.path.join(r['dir'], 'config.json')) as f:
                    if json.load(f)['size'] != 512:
                        sys.exit(f'FAILED: {r["dir"]} is tagged 512 but was not trained at 512 px')
            if sorted(r['fold'] for r in rs) != sorted(r['fold'] for r in by[m]):
                print(f'FAILED: {m}: folds at 512 px differ from folds at 352 px')
                continue
            vals = {'val_dice': [r['val']['dice'] for r in rs], 'unseen_mean_dice': [r['unseen_mean_dice'] for r in rs],
                    **{f'{SHORT[s]}_dice': [r['test'][s]['dice'] for r in rs] for s in UNSEEN_SETS}}
            new = {}
            for c in rcols:
                new[c], new[c + '_sd'] = float(np.mean(vals[c])), float(np.std(vals[c], ddof=1)) if len(rs) > 1 else 0.0
            for k in ('gflops', 'fps_fp32'):
                new[k] = float(np.mean([r['complexity'][k] for r in rs]))
            use512 = new['val_dice'] > rowd[m]['val_dice']
            for size, q in ((352, rowd[m]), (512, new)):
                cells = [fmt(q[c], q[c + '_sd']) for c in rcols]
                if use512 == (size == 512):      # selected size = higher mean val Dice
                    cells[0] = f'\\textbf{{{cells[0]}}}'
                rt.append(' & '.join([PRETTY[m] if size == 352 else '', str(size)] + cells
                                     + [f'{q["gflops"]:.0f}', f'{q["fps_fp32"]:.0f}']) + ' \\\\')
                rcsv.append(dict(method=m, size=size, n_folds=len(rs), selected=int(use512 == (size == 512)),
                                 **{k: q[k] for c in rcols for k in (c, c + '_sd')}, gflops=q['gflops'], fps_fp32=q['fps_fp32']))
            k = f'{m}512'
            put('val', k, 'dice', f'{new["val_dice"]:.3f}')
            put('unseen', k, 'dice', f'{new["unseen_mean_dice"]:.3f}')
            put('all', k, 'gflops', f'{new["gflops"]:.0f}')
            put('all', k, 'fpsfp32', f'{new["fps_fp32"]:.0f}')
            print(f'[RES512] {m:20s} val 512 {new["val_dice"]:.4f} vs 352 {rowd[m]["val_dice"]:.4f} -> '
                  f'{"512" if use512 else "352"} | unseen 512 {new["unseen_mean_dice"]:.4f} vs 352 {rowd[m]["unseen_mean_dice"]:.4f}')
        if rt:
            with open(os.path.join(out, 'resolution.tex'), 'w') as f:
                f.write('% generated by tools/make_tables.py: mean +- SD over 5 folds; selected size (higher val Dice) in bold\n'
                        '\\begin{tabular}{llccccccc}\n\\toprule\nModel & Input (px) & Val Dice & '
                        + ' & '.join(SHORT[s] for s in UNSEEN_SETS) + ' & Unseen mean & GFLOPs & FPS \\\\\n\\midrule\n'
                        + '\n'.join(rt) + '\n\\bottomrule\n\\end{tabular}\n')
            with open(os.path.join(out, 'resolution.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rcsv[0].keys()))
                w.writeheader()
                w.writerows(rcsv)
        # sensitivity: Holm p of the final model if its tests against the 512-px models joined the family
        fam = [b for b in comp if b['proposed'] == a.final]
        if fam:
            extra = []
            for m, rs in by512.items():
                acc = defaultdict(list)
                for r in rs:
                    for i, v in per_image(r).items():
                        acc[i].append(v)
                q = {i: float(np.mean(v)) for i, v in acc.items()}
                for s in UNSEEN_SETS + ['unseen_pooled', 'seen_pooled']:
                    sel = UNSEEN_SETS if s == 'unseen_pooled' else SEEN_SETS if s == 'seen_pooled' else [s]
                    keep = distinct if s == 'unseen_pooled' else in_set
                    ids = sorted(i for i in pid[a.final] if i.split('/')[0] in sel and i in q and i in keep)
                    extra.append(perm_p(np.array([pid[a.final][i] - q[i] for i in ids])))
            adj = holm(np.array([b['perm_p'] for b in fam] + extra))
            for b, q in zip(fam, adj):
                if b['set'] == 'unseen_pooled':
                    put('unseen', f'{b["proposed"]}-{b["baseline"]}', 'pwith512', fmt_p(q))
                    if b['baseline'] in (a.main or []):
                        print(f'[RES512] Holm p {b["proposed"]} vs {b["baseline"]}: {b["holm_p"]:.4g} (family {len(fam)}) -> '
                              f'{q:.4g} with the 512-px tests (family {len(adj)})')

    # ---------------------------------------------------------------- full-data runs
    full_rows = {}
    pim = {}   # full-data runs: per-image unseen Dice, averaged over seeds
    fdir = os.path.join(ROOT, a.full_dir) if a.full_dir else ''
    if fdir and os.path.isdir(fdir):
        fby = defaultdict(list)
        for r in collect(fdir, a.debug_prefix):
            if r.get('full_train'):
                fby[r['method']].append(r)
        for m, rs in sorted(fby.items()):
            fm = f'full_{m}'
            row = dict(method=fm, n_seeds=len(rs), seeds=' '.join(str(r['seed']) for r in rs))
            for s in TEST_SETS:
                v = [r['test'][s]['dice'] for r in rs]
                row[f'{SHORT[s]}_dice'] = float(np.mean(v))
                row[f'{SHORT[s]}_dice_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                put(SHORT[s], fm, 'dice', f'{row[f"{SHORT[s]}_dice"]:.3f}')
                put(SHORT[s], fm, 'sd', f'{row[f"{SHORT[s]}_dice_sd"]:.3f}')
            v = [r['unseen_mean_dice'] for r in rs]
            row['unseen_mean_dice'] = float(np.mean(v))
            row['unseen_mean_dice_sd'] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            put('unseen', fm, 'dice', f'{row["unseen_mean_dice"]:.3f}')
            put('unseen', fm, 'sd', f'{row["unseen_mean_dice_sd"]:.3f}')
            put('all', fm, 'n', str(len(rs)))
            put('all', fm, 'epoch', str(rs[0].get('stop_epoch')))
            full_rows[m] = row
            acc = defaultdict(list)   # per-image unseen Dice, averaged over seeds
            for r in rs:
                with open(os.path.join(r['dir'], 'test_per_image.csv')) as f:
                    for q in csv.DictReader(f):
                        if q['set'] in UNSEEN_SETS:
                            acc[q['id']].append(float(q['dice']))
            pim[m] = {i: float(np.mean(v)) for i, v in acc.items() if len(v) == len(rs)}
            print(f'[FULL] {fm:28s} seeds {row["seeds"]} | unseen {row["unseen_mean_dice"]:.4f} +- '
                  f'{row["unseen_mean_dice_sd"]:.4f} | ' + ' '.join(f'{SHORT[s]} {row[f"{SHORT[s]}_dice"]:.3f}' for s in TEST_SETS))
        res_std = []   # same tests on all test files (supplement)
        res = []   # (ours, comparator, d, p, ci): DinoFuse and DinoFuse-L vs both Polyp-PVTs, one Holm family
        for o in [x for x in (a.final, a.final_large) if x and x in pim]:
            for c in [c for c in ('polyppvt_b2_base', 'polyppvt_b2_msBc') if c in pim]:
                ids = sorted(set(pim[o]) & set(pim[c]))
                d_all = np.array([pim[o][i] - pim[c][i] for i in ids])
                res_std.append((o, c, d_all, perm_p(d_all), boot_ci(d_all)))
                d = d_all if a.debug_prefix else np.array([pim[o][i] - pim[c][i] for i in ids if i in distinct])
                res.append((o, c, d, perm_p(d), boot_ci(d)))
        adj = holm([x[3] for x in res]) if res else []   # x[3] = permutation p
        for (o, c, d, p, (lo, hi)), pa in zip(res_std, holm([x[3] for x in res_std]) if res_std else []):
            k = f'full_{o}-full_{c}'
            put('unseen', k, 'stddiff', sgn(d.mean()))
            put('unseen', k, 'stdci', f'[{sgn(lo)}, {sgn(hi)}]')
            put('unseen', k, 'stdp', fmt_p(pa))
            print(f'[FULL] all files {k}: diff {d.mean():+.4f} CI [{lo:+.4f}, {hi:+.4f}] Holm {pa:.4g} (n {len(d)})')
        out_rows = []
        for (o, c, d, p, (lo, hi)), pa in zip(res, adj):
            k = f'full_{o}-full_{c}'
            put('unseen', k, 'diff', sgn(d.mean()))
            put('unseen', k, 'pt', sgn(100 * d.mean(), 1))
            put('unseen', k, 'ci', f'[{sgn(lo)}, {sgn(hi)}]')
            put('unseen', k, 'p', fmt_p(pa))
            put('unseen', k, 'n', str(len(d)))
            out_rows.append(dict(a=f'full_{o}', b=f'full_{c}', n=len(d), mean_diff=float(d.mean()), ci_lo=lo,
                                 ci_hi=hi, p_perm=p, holm_p=float(pa)))
            print(f'[FULL] {k}: diff {d.mean():+.4f} CI [{lo:+.4f}, {hi:+.4f}] p {p:.4g} Holm {pa:.4g} (n {len(d)})')
        if full_rows:
            with open(os.path.join(out, 'full_data.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(next(iter(full_rows.values())).keys()))
                w.writeheader()
                w.writerows(full_rows.values())
        if out_rows:
            with open(os.path.join(out, 'full_data_comparisons.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
                w.writeheader()
                w.writerows(out_rows)
    elif a.full_dir:
        print(f'[FULL] {a.full_dir} not found: no full-data rows (runs not done yet)')

    # ---------------------------------------------------------------- recipe tests
    rtests = [(lab, 'Fourier mixing, 5 folds', f'{m}_B-{m}_base', pid.get(f'{m}_B'), pid.get(f'{m}_base'))
              for m, lab in (('pvt_fpn', 'PVTv2-B2 FPN'), ('polyppvt_b2', 'Polyp-PVT'), ('segformer_b2', 'SegFormer'),
                             ('pranet_r2n', 'PraNet'))]
    rtests.append(('Polyp-PVT', 'Full recipe, all images, 3 seeds', 'full_polyppvt_b2_msBc-full_polyppvt_b2_base',
                   pim.get('polyppvt_b2_msBc'), pim.get('polyppvt_b2_base')))
    miss = [k for _, _, k, x, y in rtests if not x or not y]
    if miss:   # the family is fixed: all five tests or none
        print(f'{"NOTE" if a.debug_prefix else "FAILED"}: recipe tests skipped, missing runs: {miss}')
    else:
        rrec = []
        for lab, what, k, x, y in rtests:
            ids = sorted(i for i in set(x) & set(y) if i.split('/')[0] in UNSEEN_SETS)
            rr = dict(model=lab, change=what, key=k)
            for tag, ids_ in (('', ids if a.debug_prefix else [i for i in ids if i in distinct]), ('std_', ids)):
                d = np.array([x[i] - y[i] for i in ids_])
                lo, hi = boot_ci(d)
                rr.update({f'{tag}n': len(d), f'{tag}mean_diff': float(d.mean()), f'{tag}ci_lo': lo, f'{tag}ci_hi': hi,
                           f'{tag}perm_p': perm_p(d), f'{tag}wins': int((d > 0).sum()), f'{tag}losses': int((d < 0).sum())})
            for s in UNSEEN_SETS[:2]:   # descriptive, no test
                rr[f'diff_{SHORT[s]}'] = float(np.mean([x[i] - y[i] for i in ids if i in distinct and i.split('/')[0] == s]))
            rrec.append(rr)
        for tag in ('', 'std_'):
            for rr, q in zip(rrec, holm(np.array([rr[f'{tag}perm_p'] for rr in rrec]))):
                rr[f'{tag}holm_p'] = float(q)
        if not a.debug_prefix and any(rr['n'] != n_dis or rr['std_n'] != n_std for rr in rrec):
            print(f'FAILED: recipe tests use {[(rr["n"], rr["std_n"]) for rr in rrec]} images, expected ({n_dis}, {n_std})')
        rtex = []
        for rr in rrec:
            k = rr['key']
            for tag, st in (('', ''), ('std_', 'std')):
                put('unseen', k, f'{st}diff', sgn(rr[f'{tag}mean_diff']))
                put('unseen', k, f'{st}pt', sgn(100 * rr[f'{tag}mean_diff'], 1))
                put('unseen', k, f'{st}ci', f'[{sgn(rr[f"{tag}ci_lo"])}, {sgn(rr[f"{tag}ci_hi"])}]')
                put('unseen', k, f'{st}p', fmt_p(rr[f'{tag}holm_p']))
            put('unseen', k, 'n', str(rr['n']))
            put('unseen', k, 'wins', str(rr['wins']))
            put('unseen', k, 'losses', str(rr['losses']))
            for s in UNSEEN_SETS[:2]:
                put(SHORT[s], k, 'pt', sgn(100 * rr[f'diff_{SHORT[s]}'], 1))
            rtex.append(' & '.join([rr['model'], rr['change'], sgn(100 * rr['mean_diff'], 1),
                                    f'[{sgn(100 * rr["ci_lo"], 1)}, {sgn(100 * rr["ci_hi"], 1)}]', fmt_p(rr['holm_p'])]
                                   + [sgn(100 * rr[f'diff_{SHORT[s]}'], 1) for s in UNSEEN_SETS[:2]]
                                   + [sgn(100 * rr['std_mean_diff'], 1), fmt_p(rr['std_holm_p'])]) + ' \\\\')
            print(f'[RECIPE] {k}: diff {rr["mean_diff"]:+.4f} CI [{rr["ci_lo"]:+.4f}, {rr["ci_hi"]:+.4f}] p {rr["perm_p"]:.4g} '
                  f'Holm {rr["holm_p"]:.4g} wins {rr["wins"]} losses {rr["losses"]} (n {rr["n"]}) | all files '
                  f'{rr["std_mean_diff"]:+.4f} Holm {rr["std_holm_p"]:.4g} (n {rr["std_n"]})')
        with open(os.path.join(out, 'recipe_tests.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rrec[0].keys()))
            w.writeheader()
            w.writerows(rrec)
        with open(os.path.join(out, 'recipe_tests_images.tex'), 'w') as f:
            f.write('% generated by tools/make_tables.py: with minus without the recipe, Dice points, pooled unseen images\n'
                    '\\begin{tabular}{llccccccc}\n\\toprule\n & & '
                    f'\\multicolumn{{5}}{{c}}{{Distinct images ($n={rrec[0]["n"]}$)}} & '
                    f'\\multicolumn{{2}}{{c}}{{All test files ($n={rrec[0]["std_n"]}$)}} \\\\\n'
                    '\\cmidrule(lr){3-7}\\cmidrule(lr){8-9}\nModel & Change & Difference & 95\\% CI & Holm $p$ & '
                    + ' & '.join(SHORT[s] for s in UNSEEN_SETS[:2]) + ' & Difference & Holm $p$ \\\\\n\\midrule\n'
                    + '\n'.join(rtex) + '\n\\bottomrule\n\\end{tabular}\n')

    # ---------------------------------------------------------------- published results + ours
    pub_path = os.path.join(ROOT, a.published)
    if a.published and os.path.isfile(pub_path):
        cols = ['Kvasir', 'ClinicDB', 'ColonDB', 'ETIS', 'CVC300']
        with open(pub_path, newline='') as f:
            pub = [r for r in csv.DictReader(f) if r['protocol'] in ('same', 'approx')]
        # rows: (name, venue, encoder, input, params, [6 Dice values as float or None]); ours appended below a rule
        pub_rows = []
        for r in pub:
            name = tex_esc(r['method']) + ('$^{\\dagger}$' if r['protocol'] == 'approx' else '')
            if r.get('cite'):
                name += f'~\\cite{{{r["cite"]}}}'
            vals = [float(r[c]) if r[c] else None for c in cols] + [float(r['unseen_mean']) if r['unseen_mean'] else None]
            pub_rows.append((name, tex_esc(r['venue_year']), tex_esc(r.get('encoder') or 'n/r'),
                             r.get('input_px') or 'n/r', tex_esc(r['params_M'] or 'n/r'), vals))
        our_rows = []
        enc, par = 'PVTv2-B2 + DINOv3 ViT-S+', ''
        if a.final in rowd:
            r = rowd[a.final]
            par = f'{r["params_m"]:.1f}' if r['params_m'] != '' else 'n/r'
            our_rows.append(('\\textbf{\\modelname} (5 folds)', 'this work', enc, '352', par,
                             [r[f'{SHORT[s]}_dice'] for s in TEST_SETS] + [r['unseen_mean_dice']]))
        if a.final in full_rows:
            r = full_rows[a.final]
            our_rows.append((f'\\textbf{{\\modelname}} (all, {r["n_seeds"]} seeds)', 'this work',
                             enc, '352', par, [r[f'{SHORT[s]}_dice'] for s in TEST_SETS] + [r['unseen_mean_dice']]))
        er = next((e for e in ens_rows if e['method'] == f'ens_{a.final}'), None)
        if er:
            our_rows.append(('\\textbf{\\modelname} (5-fold ens.\\ + TTA)', 'this work', enc, '352',
                             f'5 $\\times$ {par}', [er[f'{SHORT[s]}_dice'] for s in TEST_SETS] + [er['unseen_mean_dice']]))
        if a.final_large and a.final_large in full_rows:
            r, rl = full_rows[a.final_large], rowd.get(a.final_large)
            parl = f'{rl["params_m"]:.1f}' if rl and rl['params_m'] != '' else 'n/r'
            our_rows.append((f'\\textbf{{\\modelname-L}} (all, {r["n_seeds"]} seeds)', 'this work',
                             'PVTv2-B4 + DINOv3 ViT-B', '352', parl,
                             [r[f'{SHORT[s]}_dice'] for s in TEST_SETS] + [r['unseen_mean_dice']]))
        # re-trained Polyp-PVT on all training images: plain and with our recipe (honest reference rows)
        for m, lab in (('polyppvt_b2_base', 'Polyp-PVT, re-trained'),
                       ('polyppvt_b2_msBc', 'Polyp-PVT + our recipe')):
            if m in full_rows:
                r, rb = full_rows[m], rowd.get(m)
                parb = f'{rb["params_m"]:.1f}' if rb and rb['params_m'] != '' else 'n/r'
                our_rows.append((f'{lab} (all, {r["n_seeds"]} seeds)', 'this work',
                                 'PVTv2-B2', '352', parb,
                                 [r[f'{SHORT[s]}_dice'] for s in TEST_SETS] + [r['unseen_mean_dice']]))
        allv = pub_rows + our_rows
        top = []   # best and second best per Dice column over published + ours (3 decimals, ties included)
        for c in range(len(cols) + 1):
            top.append(sorted({round(v[5][c], 3) for v in allv if v[5][c] is not None}, reverse=True)[:2])

        def cell(v, c):
            if v is None:
                return '--'
            x = round(v, 3)
            t = f'{x:.3f}'
            if x == top[c][0]:
                return f'\\textbf{{{t}}}'
            return f'\\underline{{{t}}}' if len(top[c]) > 1 and x == top[c][1] else t

        def line(v):
            return ' & '.join(list(v[:5]) + [cell(x, c) for c, x in enumerate(v[5])]) + ' \\\\'
        with open(os.path.join(out, 'published.tex'), 'w') as f:
            f.write('% generated by tools/make_tables.py from ' + a.published + ' (mean Dice as reported; '
                    'protocol same / approx only; best per column bold, second underlined; n/r = not reported)\n'
                    '\\begin{tabular}{lllcccccccc}\n\\toprule\nMethod & Venue & Encoder & Input (px) & Params (M) & '
                    'Kvasir & ClinicDB & ColonDB & ETIS & CVC-300 & Unseen mean \\\\\n\\midrule\n'
                    + '\n'.join(line(v) for v in pub_rows)
                    + ('\n\\midrule\n' + '\n'.join(line(v) for v in our_rows) if our_rows else '')
                    + '\n\\bottomrule\n\\end{tabular}\n')
        print(f'[PUB] {len(pub_rows)} published rows + {len(our_rows)} ours')
    elif a.published:
        print(f'FAILED: published results file {a.published} not found')

    # ---------------------------------------------------------------- XAI summary
    if a.xai:
        xp = os.path.join(ROOT, a.xai)
        if not os.path.isfile(xp):
            print(f'FAILED: --xai {a.xai} not found')
        else:
            with open(xp, newline='') as f:
                xr = list(csv.DictReader(f))
            per_method = defaultdict(list)
            for r in xr:
                k = f'{short_exp(r["experiment"])}-{r["method"]}'
                put('xai', k, 'gain', f'{float(r["deletion_gain"]):.2f}')
                put('xai', k, 'ci', f'[{float(r["deletion_gain_lo"]):.2f}, {float(r["deletion_gain_hi"]):.2f}]')
                put('xai', k, 'sharegt', f'{float(r["share_gt"]):.2f}')
                put('xai', k, 'n', r['n'])
                per_method[r['method']].append(float(r['deletion_gain']))
            for mth, g in per_method.items():
                put('xai', f'mean-{mth}', 'gain', f'{np.mean(g):.2f}')
                put('xai', f'mean-{mth}', 'models', str(len(g)))
                print(f'[XAI] {mth:10s} mean deletion gain {np.mean(g):.3f} over {len(g)} models')

    # ---------------------------------------------------------------- numbers.tex
    with open(os.path.join(out, 'numbers.tex'), 'w') as f:
        f.write('% generated by tools/make_tables.py: \\res{scope}{method}{stat} values for paper/main.tex\n')
        for (sc, m, st), v in sorted(NUM.items()):
            f.write(f'\\expandafter\\def\\csname res@{sc}@{m}@{st}\\endcsname{{{v}}}\n')
    print(f'[NUM] {len(NUM)} values -> {a.out}/numbers.tex')
    print('[DONE] tables')


if __name__ == '__main__':
    main()
