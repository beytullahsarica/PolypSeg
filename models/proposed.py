"""
Proposed models (the Fourier mixing is a training option, see utils/freq_aug.py).

FBD  Foundation Boundary Decoder. A frozen DINOv3 / DINOv2 ViT (4 intermediate blocks at 1/16) gives
     appearance-robust semantics; a light CNN stem on the image gives 1/4 detail for small and flat polyps; a
     boundary head predicts the polyp contour and refines the 1/4 features with it.
     opts: backbone=dinov3_sp|dinov3_b|dinov2_s, stem=0|1, boundary=0|1, tune=<last k ViT blocks trained>
UGF  Uncertainty-Gated Fusion of a local branch (PVTv2-B2 or Res2Net-50 + FPN) and the FBD branch. A
     per-pixel gate g in (0, 1) mixes the two branch logits: fused = g * local + (1 - g) * global. The gate sees
     both branch features and, with gate=unc, the binary entropy of each branch and their disagreement |pL - pG|.
     Each branch keeps its own deep supervision, so its uncertainty stays meaningful.
     opts: local=pvt|r2n, backbone=..., stem, boundary, tune, gate=unc|feat|const|avg
       unc   full model
       feat  gate from features only (ablation: is the uncertainty input used?)
       const one learned scalar weight (ablation: is a spatial gate needed?)
       avg   fixed 0.5 (jointly trained average = control ensemble)
     model.gate_override = v (float) replaces the gate at test time (check that the gate is really used).
"""
import math

import torch
import torch.nn as nn

from .baselines import FPNBranch
from .common import ConvBNReLU, ViTFeatures, up


class FBD(nn.Module):
    def __init__(self, backbone='dinov3_sp', stem=1, boundary=1, tune=0, dim=128):
        super().__init__()
        self.bb = ViTFeatures(backbone, tune=tune)
        C = self.bb.dim
        n = len(self.bb.indices)
        self.proj = nn.ModuleList(ConvBNReLU(C, dim, 1) for _ in range(n))
        self.fuse16 = ConvBNReLU(dim * n, dim, 3)
        self.coarse = nn.Conv2d(dim, 1, 1)
        self.up8 = ConvBNReLU(dim, dim, 3)
        self.use_stem, self.use_boundary = bool(stem), bool(boundary)
        if self.use_stem:
            self.stem = nn.Sequential(ConvBNReLU(3, 32, 3, 2), ConvBNReLU(32, 32, 3),
                                      ConvBNReLU(32, 64, 3, 2), ConvBNReLU(64, 64, 3))
        self.up4 = nn.Sequential(ConvBNReLU(dim + (64 if self.use_stem else 0), 64, 3), ConvBNReLU(64, 64, 3))
        if self.use_boundary:
            self.edge_head = nn.Sequential(ConvBNReLU(64, 32, 3), nn.Conv2d(32, 1, 1))
            self.refine = nn.Sequential(ConvBNReLU(128, 64, 3), ConvBNReLU(64, 64, 3))
        self.head = nn.Conv2d(64, 1, 1)
        self.out_dim = 64

    def forward(self, x):
        H, W = x.shape[-2:]
        s8, s4 = (math.ceil(H / 8), math.ceil(W / 8)), (math.ceil(H / 4), math.ceil(W / 4))
        fs = self.bb(x)
        f16 = self.fuse16(torch.cat([p(f) for p, f in zip(self.proj, fs)], 1))
        coarse = self.coarse(f16)
        f8 = self.up8(up(f16, s8))
        f4 = up(f8, s4)
        if self.use_stem:
            f4 = torch.cat([f4, self.stem(x)], 1)
        d4 = self.up4(f4)
        edge = None
        if self.use_boundary:
            edge = self.edge_head(d4)
            d4 = d4 + self.refine(torch.cat([d4, d4 * torch.sigmoid(edge)], 1))
        logit = self.head(d4)
        return dict(out=logit, deep=[logit, coarse], edge=edge, feat=d4)

    def cam_layers(self):
        return [self.refine if self.use_boundary else self.up4]


def binary_entropy(p, eps=1e-6):
    p = p.clamp(eps, 1 - eps)
    return -(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))


class UGF(nn.Module):
    def __init__(self, local='pvt', backbone='dinov3_sp', stem=1, boundary=1, tune=0, gate='unc'):
        super().__init__()
        if gate not in ('unc', 'feat', 'const', 'avg'):
            raise ValueError(f'gate={gate}')
        self.L = FPNBranch(local)
        self.G = FBD(backbone, stem=stem, boundary=boundary, tune=tune)
        self.gate_mode = gate
        cin = self.L.out_dim + self.G.out_dim + (3 if gate == 'unc' else 0)
        if gate in ('unc', 'feat'):
            self.gate_net = nn.Sequential(ConvBNReLU(cin, 32, 3), ConvBNReLU(32, 32, 3), nn.Conv2d(32, 1, 3, padding=1))
            nn.init.zeros_(self.gate_net[-1].weight)
            nn.init.zeros_(self.gate_net[-1].bias)            # start at g = 0.5
        elif gate == 'const':
            self.g_const = nn.Parameter(torch.zeros(1))
        self.gate_override = None

    def forward(self, x):
        oL, oG = self.L(x), self.G(x)
        s = oG['out'].shape[-2:]
        lL, lG = up(oL['out'], s), oG['out']
        fL = up(oL['feat'], s)
        fG = oG['feat']
        if self.gate_mode == 'avg':
            g = torch.full_like(lG, 0.5)
        elif self.gate_mode == 'const':
            g = torch.sigmoid(self.g_const).view(1, 1, 1, 1).expand_as(lG)
        else:
            inp = [fL, fG]
            if self.gate_mode == 'unc':
                pL, pG = torch.sigmoid(lL.detach().float()), torch.sigmoid(lG.detach().float())
                inp += [binary_entropy(pL).to(fL.dtype), binary_entropy(pG).to(fL.dtype), (pL - pG).abs().to(fL.dtype)]
            g = torch.sigmoid(self.gate_net(torch.cat(inp, 1)))
        if self.gate_override is not None:
            g = torch.full_like(lG, float(self.gate_override))
        fused = g * lL + (1 - g) * lG
        return dict(out=fused, deep=[fused] + oL['deep'] + oG['deep'], edge=oG.get('edge'), gate=g,
                    branch=[lL, lG])

    def cam_layers(self):
        return self.L.cam_layers() + self.G.cam_layers()
