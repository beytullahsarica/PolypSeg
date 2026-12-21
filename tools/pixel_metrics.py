"""Sensitivity, precision and specificity of finished runs, from the saved per-image files (no model run).

test_per_image.csv holds, per image at the original mask size and threshold 0.5: dice = 2TP / (P + G), gt_frac = G / N and
pred_frac = P / N. So TP / N = dice * (gt_frac + pred_frac) / 2 exactly, and
    sensitivity = TP / G,   precision = TP / P (0 if nothing is predicted, as for Dice),   specificity = 1 - (P - TP) / (N - G).
Aggregation as for Dice: mean over the images of a set, mean over the runs (folds or seeds); seen = mean of Kvasir and
ClinicDB, unseen = mean of ColonDB, ETIS and CVC-300 (standard files). Descriptive only: no test, no model choice.
Writes tables/pixel_metrics.tex, tables/pixel_metrics.csv, tables/numbers_pixel.tex (\\res keys sens / prec / spec).
"""
import csv
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {'Kvasir': 'Kvasir', 'CVC-ClinicDB': 'ClinicDB', 'CVC-ColonDB': 'ColonDB', 'ETIS-LaribPolypDB': 'ETIS',
        'CVC-300': 'CVC-300'}
N_IMG = {'Kvasir': 100, 'ClinicDB': 62, 'ColonDB': 380, 'ETIS': 196, 'CVC-300': 60}
GROUPS = {'seen': ['Kvasir', 'ClinicDB'], 'unseen': ['ColonDB', 'ETIS', 'CVC-300']}
KEYS = ['dice', 'sens', 'prec', 'spec']
FOLD = [('unet_r34_base', 'U-Net (ResNet-34)'), ('unetpp_r34_base', 'U-Net++ (ResNet-34)'),
        ('dlv3p_r50_base', 'DeepLabV3+ (ResNet-50)'), ('r2n_fpn_base', 'Res2Net-50 FPN'),
        ('pranet_r2n_base', 'PraNet (Res2Net-50)'), ('segformer_b2_base', 'SegFormer (MiT-B2)'),
        ('pvt_fpn_base', 'PVTv2-B2 FPN (local branch)'), ('polyppvt_b2_base', 'Polyp-PVT (PVTv2-B2)'),
        ('polyppvt_b2_msBc', 'Polyp-PVT + our recipe'), ('ugf_t4Bc', '\\textbf{\\modelname}'),
        ('ugf_b4vbt4msBc', '\\modelname-L')]
FULL = [('polyppvt_b2_base', 'Polyp-PVT (PVTv2-B2)'), ('ugf_t4Bc', '\\textbf{\\modelname}'),
        ('ugf_b4vbt4msBc', '\\modelname-L'), ('polyppvt_b2_msBc', 'Polyp-PVT + our recipe')]


def run_means(path):
    """{(set, key): mean over images} of one run."""
    vals = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r['set'] not in SETS:
                continue
            d, g, p = float(r['dice']), float(r['gt_frac']), float(r['pred_frac'])
            if not 0 < g < 1:
                sys.exit(f'[ERROR] {path} {r["id"]}: gt_frac {g}')
            tp = d * (g + p) / 2
            if tp > min(g, p) + 1e-9:
                sys.exit(f'[ERROR] {path} {r["id"]}: TP {tp} > min(G {g}, P {p})')
            row = dict(dice=d, sens=tp / g, prec=tp / p if p > 0 else 0.0, spec=1 - max(p - tp, 0.0) / (1 - g))
            for k in KEYS:
                vals.setdefault((SETS[r['set']], k), []).append(row[k])
    for s, n in N_IMG.items():
        if len(vals.get((s, 'dice'), [])) != n:
            sys.exit(f'[ERROR] {path}: {s} has {len(vals.get((s, "dice"), []))} images, expected {n}')
    return {k: float(np.mean(v)) for k, v in vals.items()}


def method_stats(pattern, n_runs):
    files = sorted(glob.glob(os.path.join(ROOT, pattern)))
    if len(files) != n_runs:
        sys.exit(f'[ERROR] {pattern}: {len(files)} runs, expected {n_runs}')
    runs = [run_means(f) for f in files]
    out = {}
    for s in N_IMG:
        for k in KEYS:
            x = [r[(s, k)] for r in runs]
            out[(s, k)] = (float(np.mean(x)), float(np.std(x, ddof=1)))
    for g, members in GROUPS.items():
        for k in KEYS:
            x = [np.mean([r[(s, k)] for s in members]) for r in runs]
            out[(g, k)] = (float(np.mean(x)), float(np.std(x, ddof=1)))
    return out


def main():
    out = os.path.join(ROOT, 'tables')
    blocks = [('Five fold models', '', FOLD, 'results/ps_{}_f[0-4]_s0/test_per_image.csv', 5),
              ('All training images, three seeds', 'full_', FULL, 'results_full/ps_{}_full_s[0-2]/test_per_image.csv', 3)]
    cols = [(g, k) for g in GROUPS for k in KEYS[1:]]
    lines, rows, nums = [], [], []
    for title, prefix, methods, pat, n in blocks:
        st = {m: method_stats(pat.format(m), n) for m, _ in methods}
        lines.append(f'\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\')
        best = {c: max(round(st[m][c][0], 3) for m, _ in methods) for c in cols}
        for m, label in methods:
            cells = []
            for c in cols:
                v, sd = st[m][c]
                t = f'{v:.3f} $\\pm$ {sd:.3f}'
                cells.append(f'\\textbf{{{v:.3f}}} $\\pm$ {sd:.3f}' if round(v, 3) == best[c] else t)
            lines.append(f'{label} & ' + ' & '.join(cells) + ' \\\\')
            for (s, k), (v, sd) in st[m].items():
                rows.append(dict(block=title, method=prefix + m, set=s, metric=k, mean=v, sd=sd))
                if k != 'dice':
                    nums.append(f'\\expandafter\\def\\csname res@{s}@{prefix + m}@{k}\\endcsname{{{v:.3f}}}')
            u = st[m]
            print(f'[PIX] {prefix + m:24s} unseen dice {u[("unseen", "dice")][0]:.4f} sens {u[("unseen", "sens")][0]:.4f} '
                  f'prec {u[("unseen", "prec")][0]:.4f} spec {u[("unseen", "spec")][0]:.4f}')
        if prefix == '':
            lines.append('\\midrule')
    # check: the Dice of this script must equal the Dice of numbers.tex
    ref = open(os.path.join(out, 'numbers.tex')).read()
    for title, prefix, methods, _, _ in blocks:
        for m, _ in methods:
            v = [r['mean'] for r in rows if r['method'] == prefix + m and r['set'] == 'unseen' and r['metric'] == 'dice'][0]
            key = f'csname res@unseen@{prefix + m}@dice\\endcsname{{{v:.3f}}}'
            if key not in ref:
                sys.exit(f'[ERROR] unseen Dice {v:.3f} of {prefix + m} does not match numbers.tex')
    print('[CHECK] unseen Dice of all rows equals numbers.tex')
    with open(os.path.join(out, 'pixel_metrics.tex'), 'w') as f:
        f.write('% generated by tools/pixel_metrics.py: mean +- SD over folds / seeds; best mean per block in bold\n')
        f.write('\\begin{tabular}{l' + 'c' * len(cols) + '}\n\\toprule\n')
        f.write(' & \\multicolumn{3}{c}{Seen sets} & \\multicolumn{3}{c}{Unseen sets} \\\\\n')
        f.write('\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n')
        f.write('Method' + ' & Sensitivity & Precision & Specificity' * 2 + ' \\\\\n\\midrule\n')
        f.write('\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n')
    with open(os.path.join(out, 'pixel_metrics.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, 'numbers_pixel.tex'), 'w') as f:
        f.write('% generated by tools/pixel_metrics.py: \\res{scope}{method}{sens|prec|spec}\n' + '\n'.join(nums) + '\n')
    print(f'[DONE] {len(nums)} values -> tables/numbers_pixel.tex, tables/pixel_metrics.tex, tables/pixel_metrics.csv')


if __name__ == '__main__':
    main()
