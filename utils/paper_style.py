"""
One style for every PAPER figure (generators in tools/make_figures.py, tools/explain.py). Rules (Elsevier artwork guide):
  * widths: single column 90 mm, 1.5 column 140 mm, double column 190 mm; text 7-8 pt after scaling (no rescaling in LaTeX)
  * vector PDF with embedded TrueType fonts (fonttype 42) + PNG at 600 dpi (photos need >= 300 dpi)
  * colours readable with colour-vision deficiency (Okabe-Ito); overlays never rely on red vs green alone
  * every multi-panel figure: each panel saved on its own first (fig_<name>_<panel>), then the combined figure
    (fig_<name>_combined), see the project figure rule
  * panel labels (a), (b), ... in the combined figure only; no debug titles
"""
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MM = 1 / 25.4
WIDTH = {'single': 90 * MM, 'onehalf': 140 * MM, 'double': 190 * MM}
DPI = 600

# Okabe-Ito (colour-blind safe), RGB 0-1
OI = {'orange': (0.902, 0.624, 0.0), 'skyblue': (0.337, 0.706, 0.914), 'green': (0.0, 0.620, 0.451),
      'yellow': (0.941, 0.894, 0.259), 'blue': (0.0, 0.447, 0.698), 'vermilion': (0.835, 0.369, 0.0),
      'purple': (0.800, 0.475, 0.655), 'black': (0, 0, 0)}
POLYP = OI["vermilion"]         # polyp label / prediction

TP, FP, FN = OI['blue'], OI['orange'], OI['purple']    # error maps: correct, false alarm, missed


def setup():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'legend.fontsize': 6.5,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.5,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': DPI, 'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02, 'figure.dpi': 100,
    })


def overlay(img, mask, colour, alpha=0.6):
    """img uint8 / float (H,W,3), mask bool -> float image with the mask tinted in `colour`."""
    out = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(colour)
    return np.clip(out, 0, 1)


def save(fig, out_dir, name):
    """fig_<name>.pdf (vector, embedded fonts) + fig_<name>.png (600 dpi)."""
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'fig_{name}.{ext}'))
    plt.close(fig)


def save_panel(img, out_dir, name, width='single'):
    """One image panel on its own (no axes, no title), physical width of a column."""
    h, w = img.shape[:2]
    fw = WIDTH[width] if isinstance(width, str) else width
    fig = plt.figure(figsize=(fw, fw * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, interpolation='none')
    ax.axis('off')
    save(fig, out_dir, name)


def panel_label(ax, k):
    ax.text(0.02, 0.98, f'({chr(ord("a") + k)})', transform=ax.transAxes, ha='left', va='top', fontsize=7,
            fontweight='bold', color='white', bbox=dict(boxstyle='square,pad=0.15', fc='black', ec='none', alpha=0.6))
