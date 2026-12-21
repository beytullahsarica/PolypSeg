"""
Per-image polyp segmentation metrics at the ORIGINAL ground-truth resolution.

  dice, iou          prediction thresholded at 0.5 (raw probability); both empty -> 1
  dice_mthr, iou_mthr mean over 256 thresholds of the min-max normalised map (as the PraNet / Polyp-PVT
                     evaluation toolboxes report "mDice" / "mIoU")
  sm                 S-measure (alpha 0.5, Fan et al. 2017)
  em                 mean E-measure over 256 thresholds (Fan et al. 2018)
  wfm                weighted F-measure (beta^2 = 1, Margolin et al. 2014)
  mae                mean absolute error
S / E / wF / MAE / *_mthr use the min-max normalised map (PySODMetrics convention); dice / iou use the raw map.
Formulas follow PySODMetrics (MIT); written here without the package (no installs into the shared env).
"""
import numpy as np
from scipy import ndimage as ndi

EPS = np.spacing(1)


def _norm(p):
    lo, hi = float(p.min()), float(p.max())
    return (p - lo) / (hi - lo) if hi > lo else p.copy()


def _counts_ge(pred_u8, gt):
    """Pixels >= t for t = 0..255 inside / outside the GT (cumulative histograms)."""
    fg = np.bincount(pred_u8[gt].ravel(), minlength=256)
    bg = np.bincount(pred_u8[~gt].ravel(), minlength=256)
    fg_ge = np.cumsum(fg[::-1])[::-1].astype(np.float64)     # index t: count of values >= t
    bg_ge = np.cumsum(bg[::-1])[::-1].astype(np.float64)
    return fg_ge, bg_ge


def threshold_curves(pn, gt):
    """Dice, IoU and E-measure for thresholds t/255, t = 0..255 (binary map = pred >= t)."""
    p8 = np.clip(pn * 255, 0, 255).astype(np.uint8)
    tp, fp = _counts_ge(p8, gt)
    G = float(gt.sum())
    N = float(gt.size)
    fn = G - tp
    tn = (N - G) - fp
    den = 2 * tp + fp + fn
    dice = np.where(den > 0, 2 * tp / np.maximum(den, EPS), 1.0)
    den = tp + fp + fn
    iou = np.where(den > 0, tp / np.maximum(den, EPS), 1.0)
    # E-measure: with binary maps the alignment matrix takes 4 values (fm, gt in {0,1})
    if G == 0:
        em_sum = N - (tp + fp)
    elif G == N:
        em_sum = tp + fp
    else:
        mu_fm = (tp + fp) / N
        mu_gt = G / N

        def enh(f, g):
            af, ag = f - mu_fm, g - mu_gt
            al = 2 * af * ag / (af ** 2 + ag ** 2 + EPS)
            return (al + 1) ** 2 / 4

        em_sum = tp * enh(1, 1) + fp * enh(1, 0) + fn * enh(0, 1) + tn * enh(0, 0)
    em = em_sum / (N - 1 + EPS)
    return dice, iou, em


def _ssim(pred, gt):
    h, w = pred.shape
    n = h * w
    if n < 2:
        return 1.0 if abs(float(pred.mean()) - float(gt.mean())) < 0.5 else 0.0
    x, y = pred.mean(), gt.mean()
    sx = ((pred - x) ** 2).sum() / (n - 1)
    sy = ((gt - y) ** 2).sum() / (n - 1)
    sxy = ((pred - x) * (gt - y)).sum() / (n - 1)
    alpha = 4 * x * y * sxy
    beta = (x ** 2 + y ** 2) * (sx + sy)
    if alpha != 0:
        return alpha / (beta + EPS)
    return 1.0 if beta == 0 else 0.0


def _s_object(pred, gt):
    x = pred[gt].mean() if gt.any() else 0.0
    sd = pred[gt].std(ddof=1) if gt.sum() > 1 else 0.0
    return 2 * x / (x ** 2 + 1 + sd + EPS)


def s_measure(pn, gt, alpha=0.5):
    y = gt.mean()
    if y == 0:
        return float(1 - pn.mean())
    if y == 1:
        return float(pn.mean())
    gtf = gt.astype(np.float64)
    # object
    fg = pn * gtf
    bg = (1 - pn) * (1 - gtf)
    u = y
    so = u * _s_object(fg, gt) + (1 - u) * _s_object(bg, ~gt)
    # region (split at the GT centroid)
    h, w = gt.shape
    area = gtf.sum()
    cx = int(np.round((gtf.sum(0) * np.arange(w)).sum() / area)) + 1
    cy = int(np.round((gtf.sum(1) * np.arange(h)).sum() / area)) + 1
    w1 = cx * cy / (h * w)
    w2 = cy * (w - cx) / (h * w)
    w3 = (h - cy) * cx / (h * w)
    w4 = 1 - w1 - w2 - w3
    parts = [(slice(0, cy), slice(0, cx)), (slice(0, cy), slice(cx, w)),
             (slice(cy, h), slice(0, cx)), (slice(cy, h), slice(cx, w))]
    sr = 0.0
    for wt, (r, c) in zip((w1, w2, w3, w4), parts):
        a, b = pn[r, c], gtf[r, c]
        if a.size:
            sr += wt * _ssim(a, b)
    return float(max(0.0, alpha * so + (1 - alpha) * sr))


def _gauss2d(shape=(7, 7), sigma=5):
    m, n = [(s - 1) / 2 for s in shape]
    y, x = np.ogrid[-m:m + 1, -n:n + 1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    s = h.sum()
    return h / s if s else h


_K = _gauss2d()


def weighted_f(pn, gt, beta2=1.0):
    if not gt.any():
        return 0.0                                       # undefined without foreground (no empty GT in this data)
    E = np.abs(pn - gt)
    dst, idx = ndi.distance_transform_edt(~gt, return_indices=True)
    Et = E.copy()
    nb = ~gt
    Et[nb] = Et[idx[0][nb], idx[1][nb]]
    EA = ndi.convolve(Et, _K, mode='constant', cval=0)
    MIN_E_EA = np.where(gt & (EA < E), EA, E)
    B = np.where(gt, 1.0, 2 - np.exp(np.log(0.5) / 5 * dst))
    Ew = MIN_E_EA * B
    TPw = gt.sum() - Ew[gt].sum()
    FPw = Ew[~gt].sum()
    R = 1 - Ew[gt].mean()
    P = TPw / (TPw + FPw + EPS)
    return float((1 + beta2) * R * P / (R + beta2 * P + EPS))


def image_metrics(prob, gt, full=True):
    """prob: float array (H, W) in [0, 1] at GT size; gt: bool (H, W)."""
    pb = prob >= 0.5
    inter = float((pb & gt).sum())
    s = float(pb.sum() + gt.sum())
    union = float((pb | gt).sum())
    out = dict(dice=2 * inter / s if s > 0 else 1.0, iou=inter / union if union > 0 else 1.0,
               gt_frac=float(gt.mean()), pred_frac=float(pb.mean()))
    if not full:
        return out
    pn = _norm(prob.astype(np.float64))
    d, i, e = threshold_curves(pn, gt)
    out.update(dice_mthr=float(d.mean()), iou_mthr=float(i.mean()), em=float(e.mean()), em_max=float(e.max()),
               sm=s_measure(pn, gt), wfm=weighted_f(pn, gt), mae=float(np.abs(pn - gt).mean()))
    return out


METRIC_KEYS = ['dice', 'iou', 'dice_mthr', 'iou_mthr', 'sm', 'em', 'em_max', 'wfm', 'mae']
