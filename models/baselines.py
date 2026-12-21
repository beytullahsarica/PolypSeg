"""
Re-trained baselines. Every model returns dict(out=logit, deep=[logits for the loss], ...); logits may be at a lower
resolution than the input (the loss and the inference upsample them).

  SMPModel      U-Net / U-Net++ (ResNet-34), DeepLabV3+ (ResNet-50), SegFormer (MiT-B2) from
                segmentation_models_pytorch (ImageNet weights: smp-hub cache, ResNet-50 from weights/)
  PraNetType    PraNet (Fan et al., MICCAI 2020) re-implemented: Res2Net-50 + RFB + partial decoder + reverse
                attention, deep supervision on the 4 maps. Backbone res2net50_26w_4s (PraNet used the v1b variant).
  PolypPVTType  Polyp-PVT (Dong et al., 2023) re-implemented: PVTv2-B2 + CFM + CIM + SAM; loss on P1 and P2,
                output P1 + P2 (as in the authors' test script)
  FPNBranch     PVTv2-B2 or Res2Net-50 + light FPN decoder (64 ch at 1/4): the local branch of model C, also
                trained alone as the "best single member" control
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvBNReLU, timm_features, up, wfile


# ----------------------------------------------------------------------------- SMP
class SMPModel(nn.Module):
    def __init__(self, arch, encoder):
        super().__init__()
        import segmentation_models_pytorch as smp
        cls = {'unet': smp.Unet, 'unetpp': smp.UnetPlusPlus, 'dlv3p': smp.DeepLabV3Plus,
               'segformer': smp.Segformer}[arch]
        kw = {}
        if encoder.startswith('tu-'):              # timm encoder: weight file from weights/
            stem = {'tu-resnet50': 'resnet50.a1_in1k'}[encoder]
            kw['pretrained_cfg_overlay'] = dict(file=wfile(stem))
        self.net = cls(encoder_name=encoder, encoder_weights='imagenet', classes=1, **kw)
        print(f'[WEIGHTS] smp {arch} / {encoder} (imagenet{", " + kw["pretrained_cfg_overlay"]["file"] if kw else ", smp-hub cache"})')

    def forward(self, x):
        y = self.net(x)
        return dict(out=y, deep=[y])

    def cam_layers(self):
        return [self.net.decoder]


# ----------------------------------------------------------------------------- PraNet-type
class BasicConv2d(nn.Module):
    def __init__(self, cin, cout, k, s=1, p=0, d=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, p, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.bn(self.conv(x))


class RFB(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.relu = nn.ReLU(True)
        self.b0 = BasicConv2d(cin, cout, 1)
        self.b1 = nn.Sequential(BasicConv2d(cin, cout, 1), BasicConv2d(cout, cout, (1, 3), p=(0, 1)),
                                BasicConv2d(cout, cout, (3, 1), p=(1, 0)), BasicConv2d(cout, cout, 3, p=3, d=3))
        self.b2 = nn.Sequential(BasicConv2d(cin, cout, 1), BasicConv2d(cout, cout, (1, 5), p=(0, 2)),
                                BasicConv2d(cout, cout, (5, 1), p=(2, 0)), BasicConv2d(cout, cout, 3, p=5, d=5))
        self.b3 = nn.Sequential(BasicConv2d(cin, cout, 1), BasicConv2d(cout, cout, (1, 7), p=(0, 3)),
                                BasicConv2d(cout, cout, (7, 1), p=(3, 0)), BasicConv2d(cout, cout, 3, p=7, d=7))
        self.cat = BasicConv2d(4 * cout, cout, 3, p=1)
        self.res = BasicConv2d(cin, cout, 1)

    def forward(self, x):
        y = self.cat(torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x)], 1))
        return self.relu(y + self.res(x))


class PartialDecoder(nn.Module):
    """Aggregation of the three deepest levels (PraNet 'aggregation', Polyp-PVT 'CFM' with out_ch)."""

    def __init__(self, c, out_ch=1, relu=False):
        super().__init__()
        B = (lambda i, o, k=3, p=1: nn.Sequential(BasicConv2d(i, o, k, p=p), nn.ReLU(True))) if relu else \
            (lambda i, o, k=3, p=1: BasicConv2d(i, o, k, p=p))
        self.u1, self.u2, self.u3, self.u4 = B(c, c), B(c, c), B(c, c), B(c, c)
        self.u5 = B(2 * c, 2 * c)
        self.cat2 = B(2 * c, 2 * c)
        self.cat3 = B(3 * c, 3 * c)
        self.conv4 = B(3 * c, 3 * c) if out_ch == 1 else B(3 * c, c)
        self.conv5 = nn.Conv2d(3 * c, 1, 1) if out_ch == 1 else nn.Identity()

    def forward(self, x1, x2, x3):            # x1 deepest (1/32), x3 shallowest (1/8)
        s2, s3 = x2.shape[-2:], x3.shape[-2:]
        x2_1 = self.u1(up(x1, s2)) * x2
        x3_1 = self.u2(up(x1, s3)) * self.u3(up(x2, s3)) * x3
        x2_2 = self.cat2(torch.cat([x2_1, self.u4(up(x1, s2))], 1))
        x3_2 = self.cat3(torch.cat([x3_1, self.u5(up(x2_2, s3))], 1))
        return self.conv5(self.conv4(x3_2))


class ReverseAttention(nn.Module):
    def __init__(self, cin, mid, k, n):
        super().__init__()
        layers = [BasicConv2d(cin, mid, 1)] + [BasicConv2d(mid, mid, k, p=k // 2) for _ in range(n)]
        self.convs = nn.ModuleList(layers)
        self.last = BasicConv2d(mid, 1, k if k == 3 else 1, p=1 if k == 3 else 0)

    def forward(self, feat, prior):
        a = 1 - torch.sigmoid(prior)
        x = a.expand(-1, feat.shape[1], -1, -1) * feat
        for c in self.convs:
            x = F.relu(c(x))
        return self.last(x) + prior


class PraNetType(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.bb = timm_features('r2n')                   # strides 4, 8, 16, 32: 256, 512, 1024, 2048
        self.rfb2, self.rfb3, self.rfb4 = RFB(512, c), RFB(1024, c), RFB(2048, c)
        self.agg = PartialDecoder(c)
        self.ra4 = ReverseAttention(2048, 256, 5, 3)
        self.ra3 = ReverseAttention(1024, 64, 3, 2)
        self.ra2 = ReverseAttention(512, 64, 3, 2)

    def forward(self, x):
        _, x2, x3, x4 = self.bb(x)
        s5 = self.agg(self.rfb4(x4), self.rfb3(x3), self.rfb2(x2))        # 1/8
        s4 = self.ra4(x4, up(s5, x4.shape[-2:]))                        # 1/32
        s3 = self.ra3(x3, up(s4, x3.shape[-2:]))                        # 1/16
        s2 = self.ra2(x2, up(s3, x2.shape[-2:]))                        # 1/8
        return dict(out=s2, deep=[s5, s4, s3, s2])

    def cam_layers(self):
        return [self.ra2.convs[-1]]


# ----------------------------------------------------------------------------- Polyp-PVT-type
class ChannelAttention(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // r, 1, bias=False)
        self.fc2 = nn.Conv2d(c // r, c, 1, bias=False)

    def forward(self, x):
        a = self.fc2(F.relu(self.fc1(F.adaptive_avg_pool2d(x, 1))))
        m = self.fc2(F.relu(self.fc1(F.adaptive_max_pool2d(x, 1))))
        return torch.sigmoid(a + m)


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class GCN(nn.Module):
    def __init__(self, num_state, num_node):
        super().__init__()
        self.conv1 = nn.Conv1d(num_node, num_node, 1)
        self.conv2 = nn.Conv1d(num_state, num_state, 1, bias=False)

    def forward(self, x):                                     # x: (B, state, node)
        h = self.conv1(x.permute(0, 2, 1)).permute(0, 2, 1)
        return F.relu(self.conv2(h - x))


class SAM(nn.Module):
    """Similarity aggregation module (non-local graph reasoning guided by the low-level CIM feature)."""

    def __init__(self, c=32, mid=16, mids=4):
        super().__init__()
        self.num_s, self.num_n = mid, mids * mids
        self.priors = nn.AdaptiveAvgPool2d((mids + 2, mids + 2))
        self.conv_state = nn.Conv2d(c, mid, 1)
        self.conv_proj = nn.Conv2d(c, mid, 1)
        self.gcn = GCN(mid, self.num_n)
        self.conv_extend = nn.Conv2d(mid, c, 1, bias=False)

    def forward(self, x, edge):
        n, c, h, w = x.shape
        edge = torch.softmax(up(edge, (h, w)), dim=1)[:, 1:2]
        xs = self.conv_state(x).view(n, self.num_s, -1)
        xp = self.conv_proj(x)
        anchor = self.priors(xp * edge)[:, :, 1:-1, 1:-1].reshape(n, self.num_s, -1)
        proj = torch.softmax(torch.matmul(anchor.permute(0, 2, 1), xp.reshape(n, self.num_s, -1)), dim=1)
        node = torch.matmul(xs, proj.permute(0, 2, 1))
        node = self.gcn(node)
        y = torch.matmul(node, proj).view(n, self.num_s, h, w)
        return x + self.conv_extend(y)


class PolypPVTType(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.bb = timm_features('pvt')                    # 64, 128, 320, 512
        self.t2 = nn.Sequential(BasicConv2d(128, c, 1), nn.ReLU(True))
        self.t3 = nn.Sequential(BasicConv2d(320, c, 1), nn.ReLU(True))
        self.t4 = nn.Sequential(BasicConv2d(512, c, 1), nn.ReLU(True))
        self.cfm = PartialDecoder(c, out_ch=c, relu=True)
        self.ca, self.sa = ChannelAttention(64), SpatialAttention()
        self.t1 = nn.Sequential(BasicConv2d(64, c, 1), nn.ReLU(True))
        self.sam = SAM(c)
        self.out_cfm = nn.Conv2d(c, 1, 1)
        self.out_sam = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        x1, x2, x3, x4 = self.bb(x)
        cim = x1 * self.ca(x1)
        cim = cim * self.sa(cim)
        cfm = self.cfm(self.t4(x4), self.t3(x3), self.t2(x2))           # 1/8, c channels
        t1 = F.interpolate(self.t1(cim), size=cfm.shape[-2:], mode='bilinear', align_corners=False)
        sam = self.sam(cfm, t1)
        p1, p2 = self.out_cfm(cfm), self.out_sam(sam)
        return dict(out=p1 + p2, deep=[p1, p2])

    def cam_layers(self):
        return [self.sam]


# ----------------------------------------------------------------------------- light FPN branch
class FPNBranch(nn.Module):
    def __init__(self, key='pvt', d=64):
        super().__init__()
        self.bb = timm_features(key)
        chs = self.bb.feature_info.channels()
        self.lat = nn.ModuleList(ConvBNReLU(c, d, 1) for c in chs)
        self.smooth = nn.ModuleList(ConvBNReLU(d, d, 3) for _ in chs[:-1])
        self.fuse = ConvBNReLU(d * len(chs), d, 3)
        self.head = nn.Conv2d(d, 1, 1)
        self.aux = nn.Conv2d(d, 1, 1)
        self.out_dim = d

    def forward(self, x):
        fs = self.bb(x)
        lat = [l(f) for l, f in zip(self.lat, fs)]
        p = lat[-1]
        outs = [p]
        for i in range(len(lat) - 2, -1, -1):
            p = self.smooth[i](lat[i] + up(p, lat[i].shape[-2:]))
            outs.append(p)
        s = outs[-1].shape[-2:]
        feat = self.fuse(torch.cat([up(o, s) for o in outs], 1))       # 1/4
        logit = self.head(feat)
        aux = self.aux(lat[-1])                                          # 1/32 deep supervision
        return dict(out=logit, deep=[logit, aux], feat=feat)

    def cam_layers(self):
        return [self.fuse]
