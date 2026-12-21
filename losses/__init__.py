"""
Losses.
  structure_loss  weighted BCE + weighted IoU, weight = 1 + 5 |avgpool31(mask) - mask| (PraNet / Polyp-PVT);
                  every map in out['deep'] is upsampled to the mask size and gets this loss (deep supervision)
  edge_loss       BCE + Dice on the mask boundary (3 px band), for models that return out['edge']
  consistency     mean squared difference of the probabilities for the original and the Fourier-mixed copy
"""
import torch
import torch.nn.functional as F


def structure_loss(pred, mask):
    if pred.shape[-2:] != mask.shape[-2:]:
        pred = F.interpolate(pred, size=mask.shape[-2:], mode='bilinear', align_corners=False)
    pred = pred.float()
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    p = torch.sigmoid(pred)
    inter = ((p * mask) * weit).sum(dim=(2, 3))
    union = ((p + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def boundary_target(mask, width=3):
    k = 2 * width + 1
    dil = F.max_pool2d(mask, k, stride=1, padding=width)
    ero = -F.max_pool2d(-mask, k, stride=1, padding=width)
    return (dil - ero).clamp(0, 1)


def edge_loss(edge_logit, mask):
    if edge_logit.shape[-2:] != mask.shape[-2:]:
        edge_logit = F.interpolate(edge_logit, size=mask.shape[-2:], mode='bilinear', align_corners=False)
    t = boundary_target(mask)
    e = edge_logit.float()
    bce = F.binary_cross_entropy_with_logits(e, t)
    p = torch.sigmoid(e)
    dice = 1 - (2 * (p * t).sum(dim=(2, 3)) + 1) / (p.sum(dim=(2, 3)) + t.sum(dim=(2, 3)) + 1)
    return bce + dice.mean()


def consistency(logit_a, logit_b):
    return F.mse_loss(torch.sigmoid(logit_a.float()), torch.sigmoid(logit_b.float()))


class Criterion:
    def __init__(self, lambda_edge=1.0):
        self.lambda_edge = lambda_edge

    def __call__(self, out, mask):
        """-> (total, dict of parts as floats)."""
        seg = sum(structure_loss(m, mask) for m in out['deep'])
        parts = {'seg': seg.detach()}
        total = seg
        if out.get('edge') is not None and self.lambda_edge > 0:
            e = edge_loss(out['edge'], mask)
            total = total + self.lambda_edge * e
            parts['edge'] = e.detach()
        return total, parts
