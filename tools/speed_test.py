"""
Inference speed of all compared networks in ONE job on one GPU: batch 1, 352 px, synchronised.
Each round visits the models in a new random order, so a slow phase of the node does not hit one model only.
Reported: median over rounds, with min and max. Speed depends on the architecture, not on the trained weights.
Output: results_speed/speed.csv
"""
import csv
import gc
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models import get_model  # noqa: E402

UGF = 'gate=unc'
MODELS = [('U-Net', 'unet_r34', ''), ('U-Net++', 'unetpp_r34', ''), ('DeepLabV3+', 'dlv3p_r50', ''),
          ('PraNet', 'pranet_r2n', ''), ('Res2Net FPN', 'r2n_fpn', ''), ('SegFormer', 'segformer_b2', ''),
          ('PVTv2 FPN', 'pvt_fpn', ''), ('Polyp-PVT', 'polyppvt_b2', ''), ('DinoFuse frozen ViT', 'ugf', UGF),
          ('DinoFuse', 'ugf', UGF + ',tune=4'), ('DinoFuse B4', 'ugf', UGF + ',local=pvt4'),
          ('DinoFuse B4 tuned', 'ugf', UGF + ',local=pvt4,tune=4'),
          ('DinoFuse-L', 'ugf', UGF + ',local=pvt4,backbone=dinov3_b,tune=4')]
ROUNDS, WARMUP, ITERS = 5, 50, 200


@torch.no_grad()
def fps(model, x, amp):
    with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        for _ in range(WARMUP):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            model(x)
        torch.cuda.synchronize()
        return ITERS / (time.perf_counter() - t0)


def other_gpu_processes():
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                       capture_output=True, text=True).stdout.strip().splitlines()
    return [v for v in q if v.split(',')[0].strip() != str(os.getpid())]


def main():
    torch.backends.cudnn.benchmark = True      # as in train.py
    print(f'[GPU] {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CPU load {os.getloadavg()[0]:.1f}')
    x = torch.randn(1, 3, 352, 352, device='cuda')
    res = {m[0]: {False: [], True: []} for m in MODELS}
    nets = {}
    for name, key, opts in MODELS:
        nets[name] = get_model(key, opts).cuda().eval()
    rng = random.Random(0)
    for r in range(ROUNDS):
        order = [m[0] for m in MODELS]
        rng.shuffle(order)
        print(f'[ROUND] {r + 1}/{ROUNDS} | CPU load {os.getloadavg()[0]:.1f} | other GPU processes {other_gpu_processes() or "none"}')
        for name in order:
            for amp in (False, True):
                res[name][amp].append(fps(nets[name], x, amp))
            gc.collect()
    out = os.path.join(ROOT, 'results_speed')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'speed.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'model', 'model_opts', 'fp32_median', 'fp32_min', 'fp32_max', 'fp16_median', 'fp16_min',
                    'fp16_max', 'latency_ms_fp32', 'gpu'])
        for name, key, opts in MODELS:
            a, b = np.array(res[name][False]), np.array(res[name][True])
            w.writerow([name, key, opts] + [f'{v:.2f}' for v in (np.median(a), a.min(), a.max(), np.median(b), b.min(),
                                                                 b.max(), 1000 / np.median(a))] + [torch.cuda.get_device_name(0)])
            spread = 100 * (a.max() - a.min()) / np.median(a)
            print(f'[FPS] {name:20s} fp32 {np.median(a):6.1f} [{a.min():.1f}, {a.max():.1f}] spread {spread:4.1f} % | '
                  f'fp16 {np.median(b):6.1f} [{b.min():.1f}, {b.max():.1f}]')


if __name__ == '__main__':
    main()
