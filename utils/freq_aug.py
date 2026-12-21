"""
Appearance (colour / light / scope) randomisation in the Fourier domain, on the GPU.

For each selected image, the low-frequency AMPLITUDE spectrum is mixed with the one of a partner image from the
OTHER training centre (Kvasir <-> ClinicDB) when the batch has one, else a random partner; the PHASE (structure,
polyp shape) is kept, so the mask stays valid. lam ~ U(0, lam_max) is the mixing weight, beta the half size of the
low-frequency box relative to the image side (FDA, Yang & Soatto 2020; amplitude mix, Xu et al. 2021).
Input / output: float images in [0, 1], shape (B, 3, H, W).
"""
import torch


def partner_index(src, gen=None, partner="cross"):
    """For each i: a random j from the other centre if one is in the batch, else a random j != i.
    partner="same" (control): a random j != i from the SAME centre; none in the batch -> i itself."""
    B = src.numel()
    idx = torch.empty(B, dtype=torch.long)
    src = src.cpu()
    for i in range(B):
        cand = torch.nonzero(src != src[i]).flatten()
        if partner == "same":
            cand = torch.tensor([j for j in range(B) if j != i and src[j] == src[i]] or [i])
        if cand.numel() == 0:
            cand = torch.tensor([j for j in range(B) if j != i] or [i])
        idx[i] = cand[torch.randint(cand.numel(), (1,), generator=gen)]
    return idx


def amplitude_mix(x, src, beta=0.10, lam_max=1.0, p=0.5, gen=None, partner="cross"):
    """-> (mixed images, bool mask of the images that were changed)."""
    B, C, H, W = x.shape
    sel = torch.rand(B, generator=gen) < p
    if not sel.any():
        return x, sel.to(x.device)
    j = partner_index(src, gen, partner).to(x.device)
    lam = (torch.rand(B, generator=gen) * lam_max).to(x.device).view(B, 1, 1, 1)
    lam = lam * sel.to(x.device).view(B, 1, 1, 1).float()
    f = torch.fft.fft2(x.float(), dim=(-2, -1))
    amp, pha = f.abs(), f.angle()
    amp = torch.fft.fftshift(amp, dim=(-2, -1))
    bh, bw = max(1, int(H * beta)), max(1, int(W * beta))
    ch, cw = H // 2, W // 2
    box = torch.zeros(1, 1, H, W, device=x.device)
    box[..., ch - bh:ch + bh, cw - bw:cw + bw] = 1
    w = lam * box
    amp = (1 - w) * amp + w * amp[j]
    amp = torch.fft.ifftshift(amp, dim=(-2, -1))
    out = torch.fft.ifft2(torch.polar(amp, pha), dim=(-2, -1)).real
    return out.clamp(0, 1).to(x.dtype), sel.to(x.device)
