# DinoFuse: polyp segmentation on unseen centres

Code for the paper

> B. Sarica. *DinoFuse: fusing pyramid-transformer and DINOv3 features for polyp segmentation on unseen centres.* Submitted.

DinoFuse fuses a PVTv2-B2 branch and a partly tuned DINOv3 ViT-S+/16 branch through a per-pixel gate. Training uses Fourier
amplitude mixing between the two training centres and a consistency loss. Models are trained on Kvasir-SEG + CVC-ClinicDB and
tested on Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, CVC-300 and PolypGen.

Trained weights, per-image results and tables: https://doi.org/10.5281/zenodo.25392212

## Install

Python 3.10 and a CUDA GPU. Install [PyTorch](https://pytorch.org/get-started/locally/) first, then:

```bash
pip install -r requirements.txt
```

## Data

The images are not redistributed. Download the standard train / test split (PraNet release, about 730 MB):

```bash
bash scripts/download_data.sh
```

The splits of the paper are included:

| File | Content |
|---|---|
| `splits/folds_v2.json` | five grouped folds of the 1,450 training images |
| `datasets_prepared/manifest.csv` | every image with fold, group and MD5 |
| `tables/distinct_unseen.json` | the 539 distinct images among the 636 unseen test files |
| `splits/test_clusters_v1.csv` | groups of related frames in the unseen test sets |
| `splits/polypgen_clusters_v1.csv` | PolypGen images used, with their groups |

## Pretrained backbones

```bash
mkdir -p weights
for m in pvt_v2_b2.in1k vit_small_plus_patch16_dinov3.lvd1689m; do
  curl -fL -o weights/$m.safetensors https://huggingface.co/timm/$m/resolve/main/model.safetensors
done
```

DINOv3 weights require accepting the licence on the Hugging Face model page.
The baselines also use `pvt_v2_b4.in1k`, `res2net50_26w_4s.in1k`, `resnet50.a1_in1k` and `vit_base_patch16_dinov3.lvd1689m`.

## Test the trained models

Put the `.pth` files from Zenodo in `checkpoints/` and unzip `configs.zip` there.

```bash
k=0
d=results/ps_ugf_t4Bc_f${k}_s0; mkdir -p $d
cp checkpoints/dinofuse_fold$k.pth $d/best_model.pth
cp checkpoints/configs/dinofuse_fold${k}_config.json $d/config.json
python train.py --model ugf --tag t4Bc --model_opts gate=unc,tune=4 --fold $k --seed 0 --eval_only
```

`$d/test_results.json` holds all metrics. Expected unseen mean Dice:

| Checkpoint | Unseen mean Dice |
|---|---|
| `dinofuse_fold0.pth` | 0.826 |
| `dinofuse_fold1.pth` | 0.827 |
| `dinofuse_fold2.pth` | 0.835 |
| `dinofuse_fold3.pth` | 0.844 |
| `dinofuse_fold4.pth` | 0.831 |

Five-fold ensemble with flip test-time augmentation: `python tools/ensemble_eval.py --method ugf_t4Bc --tta`

Models trained on all 1,450 images (seed `s` = 0, 1, 2):

```bash
s=0
d=results_full/ps_ugf_t4Bc_full_s$s; mkdir -p $d; cp checkpoints/dinofuse_all_seed$s.pth $d/best_model.pth
python train.py --model ugf --tag t4Bc --model_opts gate=unc,tune=4 --fold 0 --seed $s \
  --experiment ps_ugf_t4Bc_full_s$s --results results_full --full_train 1 --stop_epoch 40 --eval_only

d=results_full/ps_polyppvt_b2_msBc_full_s$s; mkdir -p $d; cp checkpoints/polyppvt_recipe_all_seed$s.pth $d/best_model.pth
python train.py --model polyppvt_b2 --tag msBc --fold 0 --seed $s \
  --experiment ps_polyppvt_b2_msBc_full_s$s --results results_full --full_train 1 --stop_epoch 48 --eval_only
```

| Checkpoint | Unseen mean Dice |
|---|---|
| `dinofuse_all_seed0.pth` | 0.833 |
| `dinofuse_all_seed1.pth` | 0.829 |
| `dinofuse_all_seed2.pth` | 0.831 |
| `polyppvt_recipe_all_seed0.pth` | 0.846 |
| `polyppvt_recipe_all_seed1.pth` | 0.842 |
| `polyppvt_recipe_all_seed2.pth` | 0.841 |

## Train

```bash
python train.py --model ugf --tag t4Bc --model_opts gate=unc,tune=4 --freq_aug amp --lambda_cons 1.0 \
  --vit_lr_mult 0.1 --batch_size 8 --accum 2 --fold 0 --seed 0
```

Run folds 0 to 4. The checkpoint is chosen on the validation fold only.

| Model | Arguments |
|---|---|
| U-Net, U-Net++, DeepLabV3+ | `--model unet_r34`, `unetpp_r34`, `dlv3p_r50` |
| SegFormer-B2, PraNet, Polyp-PVT | `--model segformer_b2`, `pranet_r2n`, `polyppvt_b2` |
| PVTv2-B2 FPN, Res2Net-50 FPN | `--model pvt_fpn`, `r2n_fpn` |
| + Fourier mixing | `--tag B --freq_aug amp` |
| + mixing + consistency | `--tag Bc --freq_aug amp --lambda_cons 1.0` |
| Full recipe | `--tag msBc --freq_aug amp --lambda_cons 1.0 --multiscale 0.75,1,1.25 --batch_size 8 --accum 2` |
| Strong colour jitter / same-centre mixing | `--tag strong --augment strong` / `--tag Bsame --freq_aug amp --freq_partner same` |
| DinoFuse-L | `--model ugf --tag b4vbt4msBc --model_opts gate=unc,local=pvt4,backbone=dinov3_b,tune=4 --freq_aug amp --lambda_cons 1.0 --vit_lr_mult 0.1 --multiscale 0.75,1,1.25 --batch_size 4 --accum 4` |

To train on all 1,450 images add `--full_train 1 --stop_epoch N --experiment <run>_full_s<seed> --results results_full`
(N = 40 for DinoFuse, 48 for Polyp-PVT with the full recipe, 55 for Polyp-PVT).

## Tables and figures

```bash
python tools/make_tables.py            # main tables and image-level tests
python tools/pixel_metrics.py          # sensitivity, precision, specificity
python tools/cluster_tests.py          # tests with groups of related frames as the unit
python tools/prepare_polypgen.py --src <PolypGen folder> && python tools/eval_polypgen.py --src <PolypGen folder>
python tools/make_revision_tables.py   # equal-training comparison, controls, PolypGen, polyp size
python tools/make_paper_figures.py
```

## Licence

Code: MIT. DinoFuse weights: DINOv3 License (they contain DINOv3 blocks). Other files on Zenodo: CC BY 4.0.
The datasets keep the terms of their providers.
