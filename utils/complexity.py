"""Params / FLOPs / FPS for the efficiency table (batch 1, 352 x 352, after warm-up; fp32 and fp16 autocast)."""
import time

import torch


@torch.no_grad()
def model_complexity(model, device, size=352, warmup=20, iters=100):
    model.eval()
    info = {'params_m': sum(p.numel() for p in model.parameters()) / 1e6,
            'trainable_params_m': sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6,
            'input_size': size}
    x = torch.randn(1, 3, size, size, device=device)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        fc = FlopCounterMode(display=False)
        with fc:
            model(x)
        flops = fc.get_total_flops()
        info.update(gflops=flops / 1e9, gmacs=flops / 2e9, flops_note='torch FlopCounterMode (matmul / conv)')
    except Exception as e:
        info.update(gflops=None, gmacs=None, flops_note=f'not available: {e}')
    if device == 'cuda':
        for amp in (False, True):
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                for _ in range(warmup):
                    model(x)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(iters):
                    model(x)
                torch.cuda.synchronize()
            info['fps_fp16' if amp else 'fps_fp32'] = iters / (time.time() - t0)
        info['gpu'] = torch.cuda.get_device_name(0)
    return info
