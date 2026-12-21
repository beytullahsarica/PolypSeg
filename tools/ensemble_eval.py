"""
Fold ensemble (+ optional flip TTA) of one method's trained fold models. No training.

  python tools/ensemble_eval.py --method ugf_uncBc --tta            # 5 folds, seed 0 -> results/ens_ugf_uncBc_tta/

Each fold model predicts every test image (with --tta: image + horizontal + vertical flip, flipped back); the float
probabilities are averaged over the folds and evaluated exactly like a single run (utils/inference.py, original GT
size). Output files use the single-run format: test_results.json, test_per_image.csv, probs.npz.
Also reported (to separate the two effects):
  members_tta   : each fold model alone with the same TTA, test unseen mean Dice + its own val Dice (mean over folds)
Fold models were selected on their own val fold; nothing here is selected on test.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from data import (EvalSet, SEEN_SETS, TEST_SETS, UNSEEN_SETS, eval_collate, fold_split, test_rows)  # noqa: E402
from models import get_model  # noqa: E402
from train import load_ckpt, write_csv  # noqa: E402
from utils.inference import evaluate, predict, summarise  # noqa: E402
from utils.metrics import METRIC_KEYS  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, help='<model>_<tag>, e.g. ugf_uncBc')
    p.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tta', action='store_true')
    p.add_argument('--results', default='results')
    p.add_argument('--out', default='', help='default: results/ens_<method>[_tta]')
    p.add_argument('--num_workers', type=int, default=8)
    a = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    runs = [f'ps_{a.method}_f{k}_s{a.seed}' for k in a.folds]
    for r in runs:
        if not os.path.isfile(os.path.join(ROOT, a.results, r, 'best_model.pth')):
            raise FileNotFoundError(f'FAILED: {r}/best_model.pth missing')
    out_dir = a.out or os.path.join(ROOT, a.results, f'ens_{a.method}' + ('_tta' if a.tta else ''))
    os.makedirs(out_dir, exist_ok=True)
    print(f'[ENS] {a.method}: {len(runs)} fold models, tta={a.tta}, device {device} -> {out_dir}')

    trows = test_rows(ROOT)
    mk = lambda rows: torch.utils.data.DataLoader(  # noqa: E731
        EvalSet(rows), batch_size=16, shuffle=False, num_workers=a.num_workers, collate_fn=eval_collate,
        pin_memory=True)
    loaders = {s: mk(trows[s]) for s in TEST_SETS}
    pool = ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 2)))
    acc, ids, gts, members = {}, {}, {}, []
    for r in runs:
        with open(os.path.join(ROOT, a.results, r, 'config.json')) as f:
            cfg = json.load(f)
        model = get_model(cfg['model'], cfg.get('model_opts', '')).to(device)
        load_ckpt(model, os.path.join(ROOT, a.results, r, 'best_model.pth'))
        size = int(cfg.get('size', 352))
        m = dict(run=r)
        _, va = fold_split(ROOT, cfg['folds_file'], int(cfg['fold']))
        pv = predict(model, mk(va), device, size, tta=a.tta)
        m['val_dice'] = float(np.mean([x['dice'] for x in evaluate(pv['probs'], pv['gts'], pool, full=False)]))
        for s in TEST_SETS:
            pt = predict(model, loaders[s], device, size, tta=a.tta, raw=True)
            acc[s] = acc.get(s, 0) + pt['pf']
            ids[s], gts[s] = pt['ids'], pt['gts']
            m[s] = float(np.mean([x['dice'] for x in evaluate(pt['probs'], pt['gts'], pool, full=False)]))
        m['unseen_mean_dice'] = float(np.mean([m[s] for s in UNSEEN_SETS]))
        members.append(m)
        print(f'[MEMBER] {r}: val {m["val_dice"]:.4f} | unseen mean Dice {m["unseen_mean_dice"]:.4f} '
              f'(' + ', '.join(f'{s} {m[s]:.4f}' for s in TEST_SETS) + ')')
        del model
        torch.cuda.empty_cache()

    test, per_image, npz = {}, [], {}
    for s in TEST_SETS:
        pu8 = (acc[s] / len(runs) * 255).round().clip(0, 255).astype(np.uint8)
        rows = evaluate(pu8, gts[s], pool, full=True)
        for i, x in zip(ids[s], rows):
            per_image.append(dict(set=s, id=i, **x))
        test[s] = summarise(rows, METRIC_KEYS)
        npz[f'{s}__ids'], npz[f'{s}__probs'] = np.array(ids[s]), pu8
        print(f'[TEST] {s:18s} n={test[s]["n"]:3d} dice {test[s]["dice"]:.4f} iou {test[s]["iou"]:.4f} '
              f'Sm {test[s]["sm"]:.4f} Em {test[s]["em"]:.4f} wF {test[s]["wfm"]:.4f} MAE {test[s]["mae"]:.4f}')
    summary = dict(
        method=a.method, members=runs, tta=a.tta, test=test,
        unseen_mean_dice=float(np.mean([test[s]['dice'] for s in UNSEEN_SETS])),
        seen_mean_dice=float(np.mean([test[s]['dice'] for s in SEEN_SETS])),
        unseen_pooled_dice=float(np.mean([x['dice'] for x in per_image if x['set'] in UNSEEN_SETS])),
        members_tta=members,
        members_tta_unseen_mean=float(np.mean([m['unseen_mean_dice'] for m in members])),
        members_tta_val_mean=float(np.mean([m['val_dice'] for m in members])))
    print(f'[ENS] unseen mean Dice {summary["unseen_mean_dice"]:.4f} | seen {summary["seen_mean_dice"]:.4f} | '
          f'members alone (tta={a.tta}): unseen {summary["members_tta_unseen_mean"]:.4f}, '
          f'val {summary["members_tta_val_mean"]:.4f}')
    np.savez_compressed(os.path.join(out_dir, 'probs.npz'), **npz)
    write_csv(os.path.join(out_dir, 'test_per_image.csv'), per_image, ['set', 'id'] + METRIC_KEYS + ['gt_frac', 'pred_frac'])
    with open(os.path.join(out_dir, 'test_results.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    pool.shutdown()
    print(f'[DONE] {out_dir}')


if __name__ == '__main__':
    main()
