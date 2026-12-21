"""
Paper extras (CPU only, no model is run):

  results/figures/fig_architecture.pdf / .png   Figure 1 with real images (saved XAI panels of the final model + one
                                                Kvasir / ClinicDB training pair mixed with the amplitude-mix formula)
  results/figures/fig_xai_etis_<k>.pdf / .png   one panel per row (rule: project figure rule, panels first)
  results/figures/fig_xai_etis_combined.pdf     paper XAI figure built from the panel PNGs that tools/explain.py
                                                saved in results/xai_final/panels/ (no recomputation). Rows = the
                                                ETIS images that explain.py picked by its fixed rule (best / median /
                                                worst Dice of the reference run, in this order, --xai_ids); columns =
                                                image, label, and prediction / occlusion / HiResCAM for the proposed
                                                model and Polyp-PVT (the frozen XAI rule: occlusion main, HiResCAM
                                                companion)
  tables/unique_only.tex                        Dice on the unseen test sets without byte-identical copies, from
                                                tables/unique_only.csv (written by tools/make_tables.py), rows = --main
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import paper_style as ps  # noqa: E402

PRETTY = {'unet_r34_base': 'U-Net (ResNet-34)', 'unetpp_r34_base': 'U-Net++ (ResNet-34)',
          'dlv3p_r50_base': 'DeepLabV3+ (ResNet-50)', 'segformer_b2_base': 'SegFormer (MiT-B2)',
          'pranet_r2n_base': 'PraNet (Res2Net-50)', 'polyppvt_b2_base': 'Polyp-PVT (PVTv2-B2)',
          'pvt_fpn_base': 'PVTv2-B2 FPN (local branch)', 'r2n_fpn_base': 'Res2Net-50 FPN',
          'polyppvt_b2_msBc': 'Polyp-PVT + our recipe', 'ugf_t4Bc': '\\textbf{\\modelname}'}
UNSEEN = ['ColonDB', 'ETIS', 'CVC-300']
QUAL = ['unet_r34_base', 'pranet_r2n_base', 'pvt_fpn_base', 'polyppvt_b2_base', 'polyppvt_b2_msBc', 'ugf_t4Bc']   # pred panels saved by explain.py
SHORTN = {'unet_r34_base': 'U-Net', 'pranet_r2n_base': 'PraNet', 'pvt_fpn_base': 'PVTv2 FPN', 'polyppvt_b2_base': 'Polyp-PVT',
          'polyppvt_b2_msBc': 'Polyp-PVT\n+ our recipe', 'ugf_t4Bc': 'DinoFuse'}   # column titles of the qualitative figure


# ------------------------------------------------------------------------------------------------ architecture
def amp_mix_np(x, xp, beta=0.10, lam=1.0):
    """Illustration only: the formula of utils/freq_aug.amplitude_mix (low-frequency box of half size beta * side,
    weight lam, phase of x kept) in numpy, for one image pair with a fixed lam. x, xp float (H, W, 3) in [0, 1]."""
    H, W = x.shape[:2]
    bh, bw = max(1, int(H * beta)), max(1, int(W * beta))
    box = np.zeros((H, W))
    box[H // 2 - bh:H // 2 + bh, W // 2 - bw:W // 2 + bw] = 1
    out = np.empty_like(x)
    for c in range(3):
        f, fp = np.fft.fft2(x[..., c]), np.fft.fft2(xp[..., c])
        a, ap = np.fft.fftshift(np.abs(f)), np.fft.fftshift(np.abs(fp))
        a = (1 - lam * box) * a + lam * box * ap
        out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(a) * np.exp(1j * np.angle(f))))
    return np.clip(out, 0, 1)


def load_rgb(path, size=352):
    return np.asarray(Image.open(path).convert('RGB').resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0


def architecture(out, panel_dir, exp, x_path, xp_path):
    """Figure 1 with real images: a test image (input, branch probabilities, gate, output) from the saved XAI panels
    of the final model, and one real Kvasir / ClinicDB training pair for the amplitude mixing."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
    ps.setup()
    W, H = 190.0, 106.0
    fig = plt.figure(figsize=(ps.WIDTH['double'], ps.WIDTH['double'] * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    light = {k: tuple(0.78 + 0.22 * c for c in v) for k, v in ps.OI.items()}
    GREY = (0.86, 0.86, 0.86)
    LW = 0.6

    def rbox(x, y, w, h, fc, ls='-', ec='black', lw=LW, r=1.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.3,rounding_size={r}', fc=fc, ec=ec, lw=lw,
                                    ls=ls, zorder=1))

    def txt(x, y, s, fs=5.8, **kw):
        kw.setdefault('ha', 'center')
        kw.setdefault('va', 'center')
        ax.text(x, y, s, fontsize=fs, zorder=5, linespacing=1.2, **kw)

    def arrow(p, q, rad=0.0, ls='-', conn=None, color='black'):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=6.5, lw=0.65, color=color, ls=ls,
                                     connectionstyle=conn or f'arc3,rad={rad}', shrinkA=0.8, shrinkB=0.8, zorder=4))

    def thumb(img, x, y, s, label=None, below=True):
        ax.imshow(img, extent=(x, x + s, y, y + s), interpolation='bilinear', zorder=3)
        ax.add_patch(Rectangle((x, y), s, s, fill=False, ec='black', lw=0.5, zorder=4))
        if label:
            txt(x + s / 2, y - 2.0 if below else y + s + 2.0, label, fs=5.5)

    def panel(name):
        return np.asarray(Image.open(os.path.join(panel_dir, name)).convert('RGB'))

    # ---- training-only band: real Kvasir / ClinicDB pair and the mixed copy (lam = 1 shown)
    xk, xc = load_rgb(x_path), load_rgb(xp_path)
    xm = amp_mix_np(xk, xc, beta=0.10, lam=0.5)   # lam ~ U(0, 1) in training; its mean is shown
    rbox(2, 78, 112, 26, light['yellow'], ls='--')
    txt(4, 101.6, 'Training only: cross-centre Fourier amplitude mixing', fs=6.2, ha='left', fontweight='bold')
    thumb(xk, 6, 83, 14, '$x$ (Kvasir)')
    thumb(xc, 27, 83, 14, "$x'$ (ClinicDB)")
    txt(23.5, 90, '+', fs=9)
    arrow((42.5, 90), (58.5, 90))
    txt(50.5, 94.2, 'low-frequency\namplitude of $x\'$', fs=5)
    txt(50.5, 85.8, 'phase of $x$ kept', fs=5)
    thumb(xm, 60, 83, 14, r'$\tilde{x}$ (mixed, $\lambda=0.5$)')
    txt(94, 90, 'both $x$ and $\\tilde{x}$ are segmented;\nconsistency loss:\nmean squared difference\n'
        'of the two predictions', fs=5.3)
    # ---- input (a real unseen test image)
    thumb(panel('image.png'), 4, 41, 19, 'input $x$')
    arrow((13.5, 77.6), (13.5, 60.6))
    txt(15, 69, r'$x$, $\tilde{x}$', fs=5.3, ha='left')
    # ---- local branch: PVTv2-B2 pyramid (4 stages) -> FPN -> p_L
    txt(30, 70.0, 'Local branch: PVTv2-B2 (trained)', fs=6.2, ha='left', fontweight='bold')
    for k, (h, lab) in enumerate(zip((16, 13, 10, 7), ('1/4', '1/8', '1/16', '1/32'))):
        x0 = 30 + 6 * k
        ax.add_patch(Rectangle((x0, 58 - h / 2), 4.2, h, fc=light['skyblue'], ec='black', lw=LW, zorder=2))
        txt(x0 + 2.1, 48.2, lab, fs=4.8)
    rbox(60, 52, 17, 12, light['skyblue'])
    txt(68.5, 58, 'FPN\ndecoder\n$F_L$', fs=5.8)
    thumb(panel(f'{exp}_local.png'), 83, 50, 16, '$p_L=\\sigma(\\ell_L)$')
    # ---- global branch: DINOv3 ViT-S+/16, 12 blocks (first 8 frozen, last 4 tuned) -> decoder -> p_G
    txt(30, 36.3, 'Global branch: DINOv3 ViT-S+/16', fs=6.2, ha='left', fontweight='bold')
    for k in range(12):
        x0 = 30 + 2.15 * k
        ax.add_patch(Rectangle((x0, 17), 1.6, 15, fc=light['green'] if k >= 8 else GREY, ec='black', lw=0.45,
                               zorder=2))
        if k in (2, 5, 8, 11):
            ax.plot([x0 + 0.8], [33.6], marker='v', ms=2.2, color='black', zorder=5)
    txt(42.6, 14.2, '12 blocks; features of blocks 3, 6, 9, 12 (\u25bc)', fs=4.8)
    rbox(60, 16, 17, 16, light['green'])
    txt(68.5, 24, 'light\ndecoder\n+ conv stem\n+ boundary\nhead, $F_G$', fs=5.3)
    thumb(panel(f'{exp}_global.png'), 83, 16, 16, '$p_G=\\sigma(\\ell_G)$')
    # ---- gate, fusion, output
    rbox(107, 35, 16, 12, light['purple'])
    txt(115, 41, 'gate\nnetwork', fs=6)
    txt(115, 31.0, '$F_L$, $F_G$, $H(p_L)$, $H(p_G)$,\n$|p_L-p_G|$', fs=4.8)
    thumb(panel(f'{exp}_gate.png'), 128, 33, 16, 'gate $g$')
    ax.add_patch(Circle((154, 41), 3.2, fc=light['orange'], ec='black', lw=LW, zorder=3))
    txt(154, 41, '$\\Sigma$', fs=7)
    thumb(panel(f'{exp}_pred.png'), 163, 33, 16, 'output')
    txt(171, 56.5, 'fused logit\n$\\ell=g\\,\\ell_L+(1-g)\\,\\ell_G$', fs=5.5)
    # ---- arrows
    arrow((23.6, 55), (29.4, 58))                              # input -> PVT
    arrow((23.6, 45), (29.4, 24.5))                            # input -> ViT
    arrow((52.8, 58), (59.4, 58))
    arrow((56.2, 24.5), (59.4, 24.5))
    arrow((77.6, 58), (82.4, 58))
    arrow((77.6, 24.5), (82.4, 24.5))
    arrow((68.5, 51.4), (106.4, 42.5), rad=0.12, color=(0.35, 0.35, 0.35))    # F_L -> gate
    arrow((68.5, 32.6), (106.4, 39.5), rad=-0.12, color=(0.35, 0.35, 0.35))   # F_G -> gate
    arrow((99.6, 54), (106.4, 45.6))                           # p_L -> gate
    arrow((99.6, 28), (106.4, 36.4))                           # p_G -> gate
    arrow((123.6, 41), (127.4, 41))
    arrow((144.6, 41), (150.6, 41))
    arrow((99.6, 62), (154, 44.4), conn='angle,angleA=0,angleB=90,rad=0')    # p_L -> fusion
    arrow((99.6, 20), (154, 37.6), conn='angle,angleA=0,angleB=-90,rad=0')   # p_G -> fusion
    arrow((157.4, 41), (162.4, 41))
    # ---- legend + losses
    lx = 4
    for fc, ls, lab in ((light['skyblue'], '-', 'trained (local)'), (GREY, '-', 'DINOv3, frozen'),
                        (light['green'], '-', 'DINOv3, tuned / decoder'), (light['purple'], '-', 'gate'),
                        (light['yellow'], '--', 'training only')):
        ax.add_patch(Rectangle((lx, 6.4), 3, 2.4, fc=fc, ec='black', lw=0.45, ls=ls, zorder=2))
        txt(lx + 4, 7.6, lab, fs=5, ha='left')
        lx += 4 + 4 + 0.85 * len(lab) + 4
    txt(4, 2.6, 'Losses: structure loss on the fused logit, both branch logits and their auxiliary outputs; '
        'boundary loss on the boundary head; consistency loss between $x$ and $\\tilde{x}$.', fs=5, ha='left')
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')
    ax.axis('off')
    ps.save(fig, out, 'architecture')
    print('[FIG] architecture OK')


# ------------------------------------------------------------------------------------------------ XAI figure
def xai_figure(out, panels, ids, models):
    import matplotlib.pyplot as plt
    ps.setup()
    cols = [('image', None, 'image'), ('label', None, 'gt')]
    for exp, name in models:
        cols += [(f'{name}\nprediction', exp, 'pred'), (f'{name}\nocclusion', exp, 'occlusion'),
                 (f'{name}\nHiResCAM', exp, 'hirescam')]
    tags = ['best', 'median', 'worst']
    rows = []
    for k, iid in enumerate(ids):
        d = os.path.join(panels, iid)
        cells = []
        for _, exp, kind in cols:
            f = os.path.join(d, f'{kind}.png' if exp is None else f'{exp}_{kind}.png')
            if not os.path.isfile(f):
                raise FileNotFoundError(f)
            cells.append(np.asarray(Image.open(f).convert('RGB')))
        rows.append((f'{tags[k] if k < len(tags) else ""}\n{iid.split("_")[-1]}', cells))
        # one panel per row first
        fig, axs = plt.subplots(1, len(cols), figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / len(cols)))
        for c, im in enumerate(cells):
            axs[c].imshow(im, interpolation='none')
            axs[c].axis('off')
        ps.save(fig, out, f'xai_etis_{k}')
    n = len(cols)
    fig, axs = plt.subplots(len(rows), n, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / n * len(rows) + 0.35),
                            squeeze=False, gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for r, (lab, cells) in enumerate(rows):
        for c, im in enumerate(cells):
            ax = axs[r, c]
            ax.imshow(im, interpolation='none')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c][0], fontsize=6)
        axs[r, 0].set_ylabel(lab, fontsize=6.5)
    ps.save(fig, out, 'xai_etis_combined')
    print('[FIG] xai_etis OK')


# ------------------------------------------------------------------------------------------------ grids of saved panels
def plain(m):
    return PRETTY.get(m, m).replace('\\textbf{\\modelname}', 'DinoFuse')


def panel_grid(out, panels, groups, cols, name):
    """Grid of panel PNGs saved by tools/explain.py. groups = [(set label, [panel ids])]; cols = [(title, file
    suffix)], suffix 'image' / 'gt' or '<exp>_<kind>'. Each row is saved on its own first, then the combined figure."""
    import matplotlib.pyplot as plt
    ps.setup()
    tags = ['best', 'median', 'worst']
    rows = []
    for gname, ids in groups:
        for k, iid in enumerate(ids):
            cells = []
            for _, suf in cols:
                f = os.path.join(panels, iid, f'{suf}.png')
                if not os.path.isfile(f):
                    raise FileNotFoundError(f)
                cells.append(np.asarray(Image.open(f).convert('RGB')))
            rows.append((f'{gname}\n{tags[k]}', cells))
    n = len(cols)
    for r, (_, cells) in enumerate(rows):   # one panel per row first
        fig, axs = plt.subplots(1, n, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / n))
        for c, im in enumerate(cells):
            axs[c].imshow(im, interpolation='none')
            axs[c].axis('off')
        ps.save(fig, out, f'{name}_{r}')
    fig, axs = plt.subplots(len(rows), n, figsize=(ps.WIDTH['double'], ps.WIDTH['double'] / n * len(rows) + 0.3),
                            squeeze=False, gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for r, (lab, cells) in enumerate(rows):
        for c, im in enumerate(cells):
            ax = axs[r, c]
            ax.imshow(im, interpolation='none')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(cols[c][0], fontsize=6.5, fontweight='bold' if 'DinoFuse' in cols[c][0] else 'normal')
        axs[r, 0].set_ylabel(lab, fontsize=6.5)
    ps.save(fig, out, f'{name}_combined')
    print(f'[FIG] {name} OK ({len(rows)} rows)')


# ------------------------------------------------------------------------------------------------ size + speed (main methods only)
STYLE = {'unet_r34_base': ('vermilion', 'v'), 'unetpp_r34_base': ('orange', '^'), 'dlv3p_r50_base': ('yellow', 'D'),
         'r2n_fpn_base': ('purple', 'P'), 'pranet_r2n_base': ('green', 's'), 'segformer_b2_base': ('skyblue', 'X'),
         'pvt_fpn_base': ('grey', 'h'), 'polyppvt_b2_base': ('blue', 'o'), 'polyppvt_b2_msBc': ('navy', 'o'),
         'ugf_t4Bc': ('black', '*')}


def colour(m):
    c = STYLE.get(m, ('grey', 'o'))[0]
    return {'grey': (0.55, 0.55, 0.55), 'navy': (0.05, 0.15, 0.35)}.get(c) or ps.OI[c]   # navy: recipe line apart from Polyp-PVT blue


def size_figure(out, results, main):
    import matplotlib.pyplot as plt
    ps.setup()
    bins = [0, 0.01, 0.03, 0.06, 0.12, 0.25, 1.01]
    names = ['<1%', '1-3%', '3-6%', '6-12%', '12-25%', '>25%']
    with open(os.path.join(ROOT, 'tables', 'distinct_unseen.json')) as fh:
        keep = set(json.load(fh)['ids'])
    fig, ax = plt.subplots(figsize=(ps.WIDTH['double'] * 0.78, ps.WIDTH['double'] * 0.34))
    counts = None
    for m in main:
        per = {}
        for k in range(5):
            f = os.path.join(results, f'ps_{m}_f{k}_s0', 'test_per_image.csv')
            if not os.path.isfile(f):
                raise FileNotFoundError(f)
            with open(f, newline='') as fh:
                for row in csv.DictReader(fh):
                    if row['id'] in keep:
                        per.setdefault(row['id'], [[], float(row['gt_frac'])])[0].append(float(row['dice']))
        d = np.array([np.mean(v[0]) for v in per.values()])
        a = np.array([v[1] for v in per.values()])
        idx = np.digitize(a, bins) - 1
        ours, recipe = m == 'ugf_t4Bc', m == 'polyppvt_b2_msBc'
        print(f'[SIZE] {m:20s} ' + ' '.join(f'{nm} {d[idx == b].mean():.3f}' for b, nm in enumerate(names)))
        ax.plot(range(len(names)), [d[idx == b].mean() for b in range(len(names))], color=colour(m),
                marker=STYLE.get(m, ('', 'o'))[1], ms=5 if ours else 3, lw=1.8 if ours else 0.9,
                ls='--' if recipe else '-', label=plain(m), zorder=5 if ours else 2)
        counts = [(idx == b).sum() for b in range(len(names))]
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f'{nm}\n(n={c})' for nm, c in zip(names, counts)])
    if sum(counts) != len(keep):
        raise ValueError(f'size figure: {sum(counts)} images, expected {len(keep)}')
    ax.set_xlabel(f'polyp area (share of the image), {len(keep)} distinct unseen images')
    ax.set_ylabel('mean Dice')
    ax.grid(axis='y', lw=0.3, alpha=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, fontsize=6, loc='center left', bbox_to_anchor=(1.01, 0.5))
    ps.save(fig, out, 'size_dice_unseen_main')
    print('[FIG] size_dice_unseen_main OK', dict(zip(names, map(int, counts))))


def speed_figure(out, main_csv, main):
    import matplotlib.pyplot as plt
    ps.setup()
    with open(main_csv, newline='') as f:
        rows = {r['method']: r for r in csv.DictReader(f)}
    # label offsets in points (dx, dy, ha), chosen so that no label overlaps a marker or another label
    off = {'unet_r34_base': (-7, 0, 'right'), 'dlv3p_r50_base': (-9, 0, 'right'), 'unetpp_r34_base': (8, 0, 'left'),
           'r2n_fpn_base': (0, 9, 'center'), 'pranet_r2n_base': (7, 0, 'left'), 'segformer_b2_base': (-7, 0, 'right'),
           'pvt_fpn_base': (7, -3, 'left'), 'polyppvt_b2_base': (7, -1, 'left'), 'polyppvt_b2_msBc': (7, 3, 'left'),
           'ugf_t4Bc': (11, -1, 'left')}
    fig, ax = plt.subplots(figsize=(ps.WIDTH['onehalf'], ps.WIDTH['onehalf'] * 0.6))
    ax.axvline(25, color=(0.5, 0.5, 0.5), lw=0.6, ls=':')
    ax.text(26.5, 0.002, 'real-time limit used\nfor model selection (25 FPS)', fontsize=5.5, color=(0.35, 0.35, 0.35),
            transform=ax.get_xaxis_transform(), va='bottom')
    for m in main:
        r = rows[m]
        f1, f2 = float(r['fps_run1']), float(r['fps_run2'])      # two joint measurements
        x, y, p = (f1 + f2) / 2, float(r['unseen_mean_dice']), float(r['params_m'])
        ours = m == 'ugf_t4Bc'
        ax.plot([f1, f2], [y, y], color='black', lw=0.7, zorder=2)
        ax.scatter(x, y, s=4 * p if not ours else 5 * p, marker=STYLE.get(m, ('', 'o'))[1], color=colour(m),
                   edgecolor='black', lw=0.4, zorder=5 if ours else 3, alpha=0.9)
        dx, dy, ha = off.get(m, (6, 0, 'left'))
        ax.annotate(plain(m), (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=6.5 if ours else 6, fontweight='bold' if ours else 'normal')
    ax.set_xlabel('frames per second (fp32, batch 1, 352 px, V100; mean and range of two measurements)')
    ax.set_ylabel('unseen mean Dice')
    ax.set_xlim(0, 250)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.004, hi + 0.004)
    ax.grid(lw=0.3, alpha=0.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ps.save(fig, out, 'speed_accuracy_main')
    print('[FIG] speed_accuracy_main OK')


# ------------------------------------------------------------------------------------------------ recipe vs architecture
def read_rows(path, key):
    with open(path, newline='') as f:
        return {r[key]: r for r in csv.DictReader(f)}


def recipe_figure(out, runs_csv, pg_csv):
    """(a) five-fold models per architecture: standard recipe, + Fourier mixing, + mixing and consistency. (b, c) Polyp-PVT and
    DinoFuse trained on all 1,450 images under the same three recipes, on the standard unseen sets and on PolypGen (three seeds).
    Dice, mean +- SD; numbers from tables/revision_runs.csv and results_polypgen/summary.csv."""
    import matplotlib.pyplot as plt
    ps.setup()
    rows, pg = read_rows(runs_csv, 'method'), read_rows(pg_csv, 'model')
    archs = [('PraNet', 'pranet_r2n'), ('SegFormer', 'segformer_b2'), ('PVTv2 FPN', 'pvt_fpn'), ('Polyp-PVT', 'polyppvt_b2'), ('DinoFuse', 'ugf_t4')]
    steps = [('standard recipe', 'base', (0.75, 0.75, 0.75)), ('+ Fourier mixing', 'B', ps.OI['skyblue']),
             ('+ mixing + consistency', 'Bc', ps.OI['blue'])]
    recipes = [('standard', 'polyppvt_b2_base', 'ugf_t4base'), ('mixing only', 'polyppvt_b2_B', 'ugf_t4B'), ('full recipe', 'polyppvt_b2_msBc', 'ugf_t4msBc')]

    def bar(ax, x, r, col, key='unseen_mean_dice', w=0.25, label=None):
        m, s = float(r[key]), float(r[key + '_sd'])
        ax.bar(x, m, w, yerr=s, color=col, edgecolor='black', lw=0.4, label=label, error_kw=dict(lw=0.6, capsize=1.5))
        ax.text(x, m + s + 0.0012, f'{m:.3f}', ha='center', va='bottom', fontsize=5)

    def panel_a(ax):
        for j, (lab, tag, col) in enumerate(steps):
            for i, (_, a) in enumerate(archs):
                bar(ax, i + (j - 1) * 0.27, rows[a + tag if a == 'ugf_t4' else f'{a}_{tag}'], col, label=lab if i == 0 else None)
        ax.set_xticks(range(len(archs)))
        ax.set_xticklabels([a[0] for a in archs])
        ax.set_ylabel('unseen mean Dice')
        ax.set_ylim(0.76, 0.866)
        ax.legend(frameon=False, loc='upper left', ncol=3, fontsize=6, columnspacing=1.0, handlelength=1.4)

    def pair(ax, src, pre, key):
        for i, (lab, p_, d_) in enumerate(recipes):
            for x, m, col, nm in ((-0.17, p_, ps.OI['blue'], 'Polyp-PVT'), (0.17, d_, ps.OI['orange'], 'DinoFuse')):
                bar(ax, i + x, src[pre + m], col, key=key, w=0.32, label=nm if i == 0 else None)
        ax.set_xticks(range(len(recipes)))
        ax.set_xticklabels([r[0] for r in recipes])
        ax.set_ylabel('mean Dice')
        ax.set_ylim(0.80, 0.88)
        ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=6, columnspacing=1.0, handlelength=1.4)

    def panel_b(ax):
        pair(ax, rows, 'full_', 'unseen_mean_dice')

    def panel_c(ax):
        pair(ax, pg, '', 'primary')

    def clean(ax):
        ax.grid(axis='y', lw=0.3, alpha=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)

    for nm, fn in (('a', panel_a), ('b', panel_b), ('c', panel_c)):      # panels first
        fig, ax = plt.subplots(figsize=(ps.WIDTH['double'], ps.WIDTH['double'] * 0.34))
        fn(ax)
        clean(ax)
        ps.save(fig, out, f'recipe_vs_architecture_{nm}')
    fig = plt.figure(figsize=(ps.WIDTH['double'], ps.WIDTH['double'] * 0.66))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.2)
    for ax, fn, t in ((fig.add_subplot(gs[0, :]), panel_a, '(a) five fold models, standard unseen sets'),
                      (fig.add_subplot(gs[1, 0]), panel_b, '(b) all training images, standard unseen sets'),
                      (fig.add_subplot(gs[1, 1]), panel_c, '(c) all training images, PolypGen (five centres)')):
        fn(ax)
        clean(ax)
        ax.set_title(t, loc='left', fontsize=7, fontweight='bold')
    ps.save(fig, out, 'recipe_vs_architecture_combined')
    print('[FIG] recipe_vs_architecture OK')


def forest_figure(out, comp_csv, main):
    """DinoFuse minus each comparator on the distinct pooled unseen images: mean difference, 95 % CI from a bootstrap over the
    cautious groups, and the larger Holm p of the two groupings (tables/cluster_tests.csv)."""
    import matplotlib.pyplot as plt
    ps.setup()
    with open(comp_csv, newline='') as f:
        rows = {r['test'][len('ugf_t4Bc-'):]: r for r in csv.DictReader(f) if r['family'] == 'main' and r['set'] == 'unseen_pooled'}
    base = sorted([m for m in main if m not in ('ugf_t4Bc', 'polyppvt_b2_msBc')], key=lambda m: -float(rows[m]['mean_diff']))
    items = [(plain(m), rows[m]) for m in base] + [('Polyp-PVT + our recipe', rows['polyppvt_b2_msBc']),
                                                   ('Polyp-PVT + Fourier mixing only', rows['polyppvt_b2_B'])]
    n = len(items)
    fig, ax = plt.subplots(figsize=(ps.WIDTH['onehalf'], ps.WIDTH['onehalf'] * 0.52))
    ax.axvline(0, color='black', lw=0.6)
    ax.axhline(1.5, color=(0.6, 0.6, 0.6), lw=0.5, ls=':')       # baselines above, recipe-trained Polyp-PVT below
    for i, (lab, r) in enumerate(items):
        y = n - 1 - i
        d, lo, hi, q = (100 * float(r['mean_diff']), 100 * float(r['cautious_ci_lo']), 100 * float(r['cautious_ci_hi']),
                        max(float(r['cautious_holm']), float(r['fine_holm'])))
        sig = q < 0.05
        ax.plot([lo, hi], [y, y], color=ps.OI['blue'], lw=1.2, solid_capstyle='butt')
        ax.plot(d, y, 'o', ms=4.5, mec=ps.OI['blue'], mew=1.0, mfc=ps.OI['blue'] if sig else 'white', zorder=3)
        txt = '<0.001' if q < 0.001 else (f'{q:.4f}' if 0.0445 <= q < 0.0555 else f'{q:.3f}')
        ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), va='center', ha='left', fontsize=6.5)
    ax.text(1.02, n - 0.35, 'Holm $p$', transform=ax.get_yaxis_transform(), va='bottom', ha='left', fontsize=6.5, fontweight='bold')
    ax.set_yticks(range(n))
    ax.set_yticklabels([it[0] for it in items][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(f'DinoFuse minus comparator, Dice points\n({items[0][1]["n"]} distinct unseen images in {items[0][1]["cautious_units"]} groups, 95% CI)')
    ax.grid(axis='x', lw=0.3, alpha=0.5)
    ax.tick_params(axis='y', length=0)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ps.save(fig, out, 'forest_unseen')
    print('[FIG] forest_unseen OK')


def mix_examples(out, kv, cl):
    """Kvasir / ClinicDB training pairs mixed in both directions with the amplitude-mix formula (lambda 0.5 and 1)."""
    import matplotlib.pyplot as plt
    ps.setup()
    cols = ['Kvasir image $x$', 'ClinicDB image $x\'$', '$x$ mixed,\n$\\lambda=0.5$', '$x$ mixed,\n$\\lambda=1$',
            '$x\'$ mixed,\n$\\lambda=0.5$', '$x\'$ mixed,\n$\\lambda=1$']
    rows = []
    for a, b in zip(kv, cl):
        x, xp = load_rgb(a), load_rgb(b)
        rows.append([x, xp, amp_mix_np(x, xp, lam=0.5), amp_mix_np(x, xp), amp_mix_np(xp, x, lam=0.5), amp_mix_np(xp, x)])
    n, W = len(cols), ps.WIDTH['double']
    for r, cells in enumerate(rows):
        fig, axs = plt.subplots(1, n, figsize=(W, W / n))
        for ax, im in zip(axs, cells):
            ax.imshow(im, interpolation='none')
            ax.axis('off')
        ps.save(fig, out, f'mix_examples_{r}')
    fig, axs = plt.subplots(len(rows), n, figsize=(W, W / n * len(rows) + 0.3), squeeze=False, gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for r, cells in enumerate(rows):
        for c, im in enumerate(cells):
            axs[r, c].imshow(im, interpolation='none')
            axs[r, c].axis('off')
            if r == 0:
                axs[r, c].set_title(cols[c], fontsize=6.5)
    ps.save(fig, out, 'mix_examples_combined')
    print('[FIG] mix_examples OK')


# ------------------------------------------------------------------------------------------------ unique-only table
def unique_table(csv_path, out_tex, main):
    with open(csv_path, newline='') as f:
        rows = {r['method']: r for r in csv.DictReader(f)}
    miss = [m for m in main if m not in rows]
    if miss:
        print(f'FAILED: unique_only: missing {miss}')
    any_row = next(iter(rows.values()))
    head = ' & '.join(['Method'] + [f'{s} ($n={any_row[f"{s}_n_unique"]}$)' for s in UNSEEN] + ['Unseen mean', 'ColonDB + ETIS'])
    body = []
    order = sorted([m for m in main if m in rows],
                   key=lambda m: np.mean([float(rows[m][f'{s}_dice_unique']) for s in UNSEEN]))
    vals = {m: [round(float(rows[m][f'{s}_dice_unique']), 3) for s in UNSEEN] for m in order}
    for m in order:   # unseen mean from the unrounded values, ranked at 3 decimals
        vals[m].append(round(float(np.mean([float(rows[m][f'{s}_dice_unique']) for s in UNSEEN])), 3))
    for m in order:   # two independent sources only: CVC-300 repeats ColonDB images
        vals[m].append(round(float(np.mean([float(rows[m][f'{s}_dice_unique']) for s in UNSEEN[:2]])), 3))
    top = [sorted({vals[m][c] for m in order}, reverse=True)[:2] for c in range(len(UNSEEN) + 2)]

    def mark(x, c):   # best per column bold, second underlined (ties included)
        t = f'{x:.3f}'
        return f'\\textbf{{{t}}}' if x == top[c][0] else (f'\\underline{{{t}}}' if len(top[c]) > 1 and x == top[c][1] else t)
    for m in order:
        body.append(' & '.join([PRETTY.get(m, m.replace('_', '\\_'))] + [mark(x, c) for c, x in enumerate(vals[m])])
                    + ' \\\\')
    with open(out_tex, 'w') as f:
        f.write('% generated by tools/make_paper_figures.py from tables/unique_only.csv: mean Dice over 5 folds on the\n'
                '% unseen test sets with byte-identical copies removed\n\\begin{tabular}{lccccc}\n\\toprule\n'
                + head + ' \\\\\n\\midrule\n' + '\n'.join(body) + '\n\\bottomrule\n\\end{tabular}\n')
    print(f'[TAB] unique_only.tex {len(body)} rows')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='results/figures')
    p.add_argument('--panels', default='results/xai_final/panels')
    p.add_argument('--xai_ids', nargs='+', required=True, help='ETIS panel folders in rule order (best median worst)')
    p.add_argument('--main', nargs='+', required=True, help='rows of tables/unique_only.tex')
    p.add_argument('--arch_id', default='CVC-ColonDB_28', help='panel folder for Figure 1 (median ColonDB image by the explain.py rule)')
    p.add_argument('--mix_pair', nargs=2, required=True, help='Kvasir and ClinicDB training images for the mixing illustration')
    p.add_argument('--unseen_ids', nargs=9, required=True, help='ColonDB, ETIS, CVC-300 panel folders, 3 each (best median worst)')
    p.add_argument('--mix_kvasir', nargs='+', required=True, help='Kvasir training images of the mixing examples')
    p.add_argument('--mix_clinic', nargs='+', required=True, help='ClinicDB training images of the mixing examples (same number)')
    a = p.parse_args()

    def groups():
        u = a.unseen_ids
        return [('ColonDB', u[0:3]), ('ETIS', u[3:6]), ('CVC-300', u[6:9])]
    out = os.path.join(ROOT, a.out)
    ok = True
    for name, fn in (('architecture', lambda: architecture(out, os.path.join(ROOT, a.panels, a.arch_id), 'ps_ugf_t4Bc_f0_s0',
                                                             os.path.join(ROOT, a.mix_pair[0]), os.path.join(ROOT, a.mix_pair[1]))),
                     ('xai', lambda: xai_figure(out, os.path.join(ROOT, a.panels), a.xai_ids,
                                                [('ps_ugf_t4Bc_f0_s0', 'DinoFuse'),
                                                 ('ps_polyppvt_b2_base_f0_s0', 'Polyp-PVT')])),
                     ('qualitative', lambda: panel_grid(out, os.path.join(ROOT, a.panels), groups(), [('image', 'image'), ('label', 'gt')]
                                                        + [(SHORTN.get(m, plain(m)), f'ps_{m}_f0_s0_pred') for m in QUAL], 'qualitative_unseen')),
                     ('xai_unseen', lambda: panel_grid(out, os.path.join(ROOT, a.panels), groups(), [('image', 'image'), ('label', 'gt'),
                                                       ('DinoFuse\nocclusion', 'ps_ugf_t4Bc_f0_s0_occlusion'), ('DinoFuse\nHiResCAM', 'ps_ugf_t4Bc_f0_s0_hirescam'),
                                                       ('DinoFuse\ngate $g$', 'ps_ugf_t4Bc_f0_s0_gate'),
                                                       ('Polyp-PVT\nocclusion', 'ps_polyppvt_b2_base_f0_s0_occlusion'), ('Polyp-PVT\nHiResCAM', 'ps_polyppvt_b2_base_f0_s0_hirescam')], 'xai_unseen')),
                     ('size', lambda: size_figure(out, os.path.join(ROOT, 'results'), a.main)),
                     ('speed', lambda: speed_figure(out, os.path.join(ROOT, 'tables', 'main_results.csv'), a.main)),
                     ('recipe', lambda: recipe_figure(out, os.path.join(ROOT, 'tables', 'revision_runs.csv'),
                                                      os.path.join(ROOT, 'results_polypgen', 'summary.csv'))),
                     ('forest', lambda: forest_figure(out, os.path.join(ROOT, 'tables', 'cluster_tests.csv'), a.main)),
                     ('mix', lambda: mix_examples(out, [os.path.join(ROOT, f) for f in a.mix_kvasir],
                                                  [os.path.join(ROOT, f) for f in a.mix_clinic])),
                     ('unique', lambda: unique_table(os.path.join(ROOT, 'tables', 'unique_only.csv'),
                                                     os.path.join(ROOT, 'tables', 'unique_only.tex'), a.main))):
        try:
            fn()
        except Exception as e:  # report every step, then fail
            import traceback
            traceback.print_exc()
            print(f'FAILED: {name}: {type(e).__name__}: {e}')
            ok = False
    if not ok:
        sys.exit(1)
    print('[DONE] paper figures')


if __name__ == '__main__':
    main()
