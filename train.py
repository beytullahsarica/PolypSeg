"""
Train ONE model on ONE fold (val = fold k of splits/folds_v2.json), select the checkpoint on val Dice, then test on
the five standard test sets.

Experiment name (default): ps_<model>_<tag>_f<fold>_s<seed>  ->  results/<name>/
  config.json          all arguments, split file, counts, versions
  history.csv          per epoch: lr, train loss (+ parts), val loss, val Dice / IoU, time, peak memory
  best_model.pth       best val Dice (frozen pretrained backbones are left out; they are in weights/)
  test_results.json    per test set mean metrics (+ unique-image version), seen / unseen means, val metrics,
                       complexity (params, GFLOPs, FPS), gate checks for UGF
  test_per_image.csv   per image metrics (val rows too, set = "val")
  probs.npz            uint8 probability maps at 352 px: val + each test set (+ gate / branch maps for UGF)
A run with test_results.json is skipped unless --overwrite. --eval_only re-tests best_model.pth.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data import (EvalSet, TEST_SETS, TrainSet, UNSEEN_SETS, SEEN_SETS, eval_collate, fold_split,  # noqa: E402
                  normalise, test_rows)
from losses import Criterion, consistency  # noqa: E402
from models import frozen_prefixes, get_model  # noqa: E402
from utils.complexity import model_complexity  # noqa: E402
from utils.freq_aug import amplitude_mix  # noqa: E402
from utils.inference import evaluate, predict, summarise  # noqa: E402
from utils.metrics import METRIC_KEYS  # noqa: E402


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--model_opts', default='')
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='base')
    p.add_argument('--experiment', default='')
    p.add_argument('--folds_file', default='splits/folds_v2.json')
    p.add_argument('--results', default='results')
    p.add_argument('--size', type=int, default=352)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=30, help='stop after this many epochs without a better val Dice')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--accum', type=int, default=1, help='gradient accumulation steps (effective batch = bs x accum)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--enc_lr_mult', type=float, default=1.0, help='lr multiplier for pretrained backbones')
    p.add_argument('--vit_lr_mult', type=float, default=1.0, help='extra lr multiplier for tuned DINO ViT blocks')
    p.add_argument('--multiscale', default='', help='e.g. 0.75,1,1.25: one random train scale per batch '
                                                    '(size rounded to a multiple of 32; eval stays at --size)')
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--warmup_epochs', type=float, default=1.0)
    p.add_argument('--clip', type=float, default=0.5)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--augment', default='std', choices=['std', 'strong', 'geom', 'none'])
    p.add_argument('--lambda_edge', type=float, default=1.0)
    # Fourier amplitude mixing
    p.add_argument('--freq_aug', default='none', choices=['none', 'amp'])
    p.add_argument('--freq_beta', type=float, default=0.10)
    p.add_argument('--freq_lam', type=float, default=1.0)
    p.add_argument('--freq_p', type=float, default=0.5)
    p.add_argument('--freq_partner', default='cross', choices=['cross', 'same'], help='centre of the amplitude partner')
    p.add_argument('--lambda_cons', type=float, default=0.0, help='>0: forward original + mixed copy, consistency')
    # run control
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--limit_batches', type=int, default=0, help='debug: batches per epoch')
    p.add_argument('--limit_train', type=int, default=0, help='debug: train images')
    p.add_argument('--limit_eval', type=int, default=0, help='debug: val / test images per set')
    p.add_argument('--max_minutes', type=float, default=0, help='stop training after this (test still runs)')
    p.add_argument('--full_train', type=int, default=0,
                   help='1: train on ALL training images (fold k val included); no checkpoint selection, needs --stop_epoch')
    p.add_argument('--stop_epoch', type=int, default=0, help='with --full_train: save the model after this epoch and stop')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--eval_only', action='store_true')
    p.add_argument('--no_complexity', action='store_true')
    return p.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


def is_backbone(name):
    return name.startswith(('bb.', 'net.encoder.', 'L.bb.', 'G.bb.'))


def build_optimizer(model, a):
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = (is_backbone(n), '.vit.' in n or n.startswith('vit.'), p.ndim <= 1 or n.endswith('.bias'))
        groups.setdefault(key, []).append(p)
    pg = []
    for (bb, vit, no_wd), params in sorted(groups.items()):
        lr = a.lr * (a.enc_lr_mult if bb else 1.0) * (a.vit_lr_mult if vit else 1.0)
        pg.append({'params': params, 'lr': lr, 'weight_decay': 0.0 if no_wd else a.wd})
        print(f"[OPT] {'backbone' if bb else 'decoder'}{' ViT' if vit else ''}{' (no wd)' if no_wd else ''}: "
              f"{sum(p.numel() for p in params) / 1e6:.2f}M params, lr {pg[-1]['lr']:.1e}")
    return torch.optim.AdamW(pg)


def save_ckpt(model, path, extra):
    pre = frozen_prefixes(model)
    sd = {k: v for k, v in model.state_dict().items() if not any(k.startswith(p) for p in pre)}
    tmp = path + '.tmp'
    torch.save(dict(state_dict=sd, frozen_prefixes=pre, **extra), tmp)
    os.replace(tmp, path)


def load_ckpt(model, path):
    ck = torch.load(path, map_location='cpu')
    res = model.load_state_dict(ck['state_dict'], strict=False)
    pre = ck.get('frozen_prefixes', [])
    bad = [k for k in res.missing_keys if not any(k.startswith(p) for p in pre)]
    if bad or res.unexpected_keys:
        raise RuntimeError(f'checkpoint mismatch: missing {bad[:5]}, unexpected {res.unexpected_keys[:5]}')
    return ck


def split_out(out, B):
    def s(v, k):
        if v is None:
            return None
        if isinstance(v, list):
            return [t[k * B:(k + 1) * B] for t in v]
        return v[k * B:(k + 1) * B]
    return tuple({key: s(v, k) for key, v in out.items()} for k in (0, 1))


def write_csv(path, rows, cols):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    a = get_args()
    name = a.experiment or f'ps_{a.model}_{a.tag}_f{a.fold}_s{a.seed}'
    out_dir = os.path.join(ROOT, a.results, name)
    res_path = os.path.join(out_dir, 'test_results.json')
    if os.path.isfile(res_path) and not (a.overwrite or a.eval_only):
        print(f'[SKIP] {res_path} exists (use --overwrite)')
        return
    os.makedirs(out_dir, exist_ok=True)
    set_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = bool(a.amp) and device == 'cuda'
    print(f'[RUN] {name} | device {device} '
          f'{torch.cuda.get_device_name(0) if device == "cuda" else ""} | torch {torch.__version__}')

    tr_rows, va_rows = fold_split(ROOT, a.folds_file, a.fold)
    if a.full_train:   # all training images; the val rows stay only as a fit monitor (they are in training)
        if a.stop_epoch < 1:
            raise ValueError('FAILED: --full_train needs --stop_epoch >= 1')
        tr_rows = tr_rows + va_rows
        print(f'[FULL] training on all {len(tr_rows)} images, fixed stop at epoch {a.stop_epoch}, no checkpoint selection')
    folds_path = a.folds_file if os.path.isabs(a.folds_file) else os.path.join(ROOT, a.folds_file)
    cfg = dict(vars(a), experiment=name, n_train=len(tr_rows), n_val=len(va_rows), folds_md5=md5(folds_path),
               torch=torch.__version__,
               effective_batch=a.batch_size * a.accum)
    if not a.eval_only:
        with open(os.path.join(out_dir, 'config.json'), 'w') as f:
            json.dump(cfg, f, indent=1)

    model = get_model(a.model, a.model_opts).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[MODEL] {a.model} {a.model_opts} | params {n_par / 1e6:.2f}M, trainable {n_tr / 1e6:.2f}M')
    ckpt_path = os.path.join(out_dir, 'best_model.pth')
    pool = ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2)))
    mk_eval = lambda rows: torch.utils.data.DataLoader(  # noqa: E731
        EvalSet(rows, a.size, a.limit_eval), batch_size=16, shuffle=False, num_workers=a.num_workers,
        collate_fn=eval_collate, pin_memory=True)
    val_loader = mk_eval(va_rows)

    history, best, best_epoch = [], -1.0, 0
    t_start = time.time()
    if not a.eval_only:
        train_ds = TrainSet(tr_rows, a.size, a.augment, a.limit_train)
        g = torch.Generator()
        g.manual_seed(a.seed)
        loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True,
                                             num_workers=a.num_workers, pin_memory=True, generator=g,
                                             persistent_workers=a.num_workers > 0)
        steps_per_epoch = max(1, (min(len(loader), a.limit_batches) if a.limit_batches else len(loader)) // a.accum)
        total = steps_per_epoch * a.epochs
        warm = max(1, int(a.warmup_epochs * steps_per_epoch))
        opt = build_optimizer(model, a)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else
            0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
        crit = Criterion(a.lambda_edge)
        fgen = torch.Generator()
        fgen.manual_seed(a.seed + 1000)
        scales = [float(v) for v in a.multiscale.split(',')] if a.multiscale else []
        scale_rng = random.Random(a.seed + 2000)
        if scales:
            print(f'[TRAIN] multi-scale training: {scales} x {a.size} px (one random scale per batch)')
        params = [p for p in model.parameters() if p.requires_grad]
        n_bad = 0
        print(f'[TRAIN] {len(train_ds)} images, {steps_per_epoch} steps/epoch, batch {a.batch_size} x accum {a.accum}, '
              f'epochs {a.epochs}, patience {a.patience}, freq_aug {a.freq_aug}, lambda_cons {a.lambda_cons}')
        for epoch in range(1, a.epochs + 1):
            model.train()
            t0 = time.time()
            if device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            sums, n_it = {}, 0
            opt.zero_grad(set_to_none=True)
            for it, (x, y, src, _) in enumerate(loader):
                if a.limit_batches and it >= a.limit_batches:
                    break
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if scales:
                    sc = scale_rng.choice(scales)
                    sz = int(round(a.size * sc / 32) * 32)
                    if sz != x.shape[-1]:
                        x = torch.nn.functional.interpolate(x, size=(sz, sz), mode='bilinear', align_corners=False)
                        y = torch.nn.functional.interpolate(y, size=(sz, sz), mode='nearest')
                parts = {}
                if a.freq_aug == 'amp':
                    xs, _ = amplitude_mix(x, src, a.freq_beta, a.freq_lam, a.freq_p, fgen, a.freq_partner)
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    if a.freq_aug == 'amp' and a.lambda_cons > 0:
                        B = x.shape[0]
                        o1, o2 = split_out(model(normalise(torch.cat([x, xs]))), B)
                        l1, parts = crit(o1, y)
                        l2, _ = crit(o2, y)
                        c = consistency(o1['out'], o2['out'])
                        loss = 0.5 * (l1 + l2) + a.lambda_cons * c
                        parts['cons'] = c.detach()
                    else:
                        out = model(normalise(xs if a.freq_aug == 'amp' else x))
                        loss, parts = crit(out, y)
                if not torch.isfinite(loss):
                    n_bad += 1
                    print(f'[WARN] non-finite loss at epoch {epoch} it {it} ({n_bad})')
                    if n_bad > 10:
                        raise RuntimeError('FAILED: more than 10 non-finite losses')
                    opt.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss / a.accum).backward()
                if (it + 1) % a.accum == 0:
                    scaler.unscale_(opt)
                    if a.clip > 0:
                        torch.nn.utils.clip_grad_norm_(params, a.clip)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                sums['loss'] = sums.get('loss', 0.0) + float(loss)
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                n_it += 1
            pv = predict(model, val_loader, device, a.size, amp)
            vrows = evaluate(pv['probs'], pv['gts'], pool, full=False)
            vd = float(np.mean([r['dice'] for r in vrows]))
            vi = float(np.mean([r['iou'] for r in vrows]))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else 0.0
            row = dict(epoch=epoch, lr=opt.param_groups[-1]['lr'], train_loss=sums.get('loss', 0) / max(1, n_it),
                       train_seg=sums.get('seg', 0) / max(1, n_it), train_edge=sums.get('edge', 0) / max(1, n_it),
                       train_cons=sums.get('cons', 0) / max(1, n_it), val_loss=pv['loss'], val_dice=vd, val_iou=vi,
                       epoch_time_s=time.time() - t0, peak_mem_gb=mem, best=0)
            if (not a.full_train and vd > best) or (a.full_train and epoch == a.stop_epoch):
                best, best_epoch = vd, epoch
                row['best'] = 1
                save_ckpt(model, ckpt_path, dict(epoch=epoch, val_dice=vd, config=cfg))
            history.append(row)
            write_csv(os.path.join(out_dir, 'history.csv'), history, list(row.keys()))
            print(f'[EPOCH] {epoch:3d} loss {row["train_loss"]:.4f} val_loss {pv["loss"]:.4f} val_dice {vd:.4f} '
                  f'val_iou {vi:.4f} best {best:.4f}@{best_epoch} | {row["epoch_time_s"]:.0f}s | mem {mem:.2f} GB')
            if a.full_train and epoch >= a.stop_epoch:
                print(f'[STOP] fixed stop epoch {a.stop_epoch} (full training)')
                break
            if not a.full_train and epoch - best_epoch >= a.patience:
                print(f'[STOP] no better val Dice for {a.patience} epochs')
                break
            if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
                print(f'[STOP] time budget {a.max_minutes} min reached')
                break
        del loader, train_ds
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f'FAILED: no checkpoint written ({ckpt_path})')
    ck = load_ckpt(model, ckpt_path)
    best_epoch, best = ck.get('epoch', best_epoch), ck.get('val_dice', best)
    print(f'[BEST] epoch {best_epoch}, val Dice {best:.4f}')

    # ------------------------------------------------------------------ final evaluation
    is_ugf = a.model == 'ugf'
    npz, per_image, summary = {}, [], {}
    pv = predict(model, val_loader, device, a.size, amp, extra=is_ugf)
    vrows = evaluate(pv['probs'], pv['gts'], pool, full=True)
    for i, r in zip(pv['ids'], vrows):
        per_image.append(dict(set='val', id=i, **r))
    summary['val'] = summarise(vrows, METRIC_KEYS)
    npz['val__ids'], npz['val__probs'] = np.array(pv['ids']), pv['probs']
    for k in ('gate', 'pL', 'pG'):
        if k in pv:
            npz[f'val__{k}'] = pv[k]
    trows = test_rows(ROOT)
    try:
        uniq = {s: set(r['id'] for r in v) for s, v in test_rows(ROOT, unique_only=True).items()}
    except FileNotFoundError:
        uniq = None
    test = {}
    for s in TEST_SETS:
        loader = mk_eval(trows[s])
        pt = predict(model, loader, device, a.size, amp, extra=is_ugf)
        rows = evaluate(pt['probs'], pt['gts'], pool, full=True)
        for i, r in zip(pt['ids'], rows):
            per_image.append(dict(set=s, id=i, **r))
        test[s] = summarise(rows, METRIC_KEYS)
        if uniq is not None:
            test[s]['unique'] = summarise([r for i, r in zip(pt['ids'], rows) if i in uniq[s]], ['dice', 'iou'])
        npz[f'{s}__ids'], npz[f'{s}__probs'] = np.array(pt['ids']), pt['probs']
        for k in ('gate', 'pL', 'pG'):
            if k in pt:
                npz[f'{s}__{k}'] = pt[k]
        if is_ugf and model.gate_mode in ('unc', 'feat'):         # is the gate used? replace it by constants
            test[s]['gate_override'] = {}
            for v in (0.0, 0.5, 1.0):
                model.gate_override = v
                po = predict(model, loader, device, a.size, amp)
                ro = evaluate(po['probs'], po['gts'], pool, full=False)
                test[s]['gate_override'][str(v)] = summarise(ro, ['dice', 'iou'])
            model.gate_override = None
            test[s]['gate_mean'] = float(pt['gate'].mean() / 255.0)
        print(f'[TEST] {s:18s} n={test[s]["n"]:3d} dice {test[s]["dice"]:.4f} iou {test[s]["iou"]:.4f} '
              f'mDice(thr) {test[s]["dice_mthr"]:.4f} Sm {test[s]["sm"]:.4f} Em {test[s]["em"]:.4f} '
              f'wF {test[s]["wfm"]:.4f} MAE {test[s]["mae"]:.4f}')
    summary.update(
        test=test,
        unseen_mean_dice=float(np.mean([test[s]['dice'] for s in UNSEEN_SETS])),
        seen_mean_dice=float(np.mean([test[s]['dice'] for s in SEEN_SETS])),
        unseen_pooled_dice=float(np.mean([r['dice'] for r in per_image if r['set'] in UNSEEN_SETS])),
        unseen_mean_dice_mthr=float(np.mean([test[s]['dice_mthr'] for s in UNSEEN_SETS])))
    print(f'[TEST] unseen mean Dice {summary["unseen_mean_dice"]:.4f} | seen mean Dice {summary["seen_mean_dice"]:.4f}')
    if not a.no_complexity:
        summary['complexity'] = model_complexity(model, device, a.size)
        print(f'[COMPLEXITY] {summary["complexity"]}')
    summary.update(experiment=name, model=a.model, model_opts=a.model_opts, tag=a.tag, fold=a.fold, seed=a.seed,
                   best_epoch=best_epoch, best_val_dice=best, epochs_run=len(history) or None,
                   full_train=a.full_train, stop_epoch=a.stop_epoch,
                   train_minutes=(time.time() - t_start) / 60, n_train=len(tr_rows), n_val=len(va_rows))
    np.savez_compressed(os.path.join(out_dir, 'probs.npz'), **npz)
    write_csv(os.path.join(out_dir, 'test_per_image.csv'), per_image, ['set', 'id'] + METRIC_KEYS + ['gt_frac', 'pred_frac'])
    with open(res_path, 'w') as f:
        json.dump(summary, f, indent=1)
    pool.shutdown()
    if device == 'cuda':
        print(f'[MEM] peak during test {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    print(f'[DONE] {name} -> {out_dir}')


if __name__ == '__main__':
    main()
