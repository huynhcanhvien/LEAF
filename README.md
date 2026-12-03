# LEAF: Latency-Budgeted Efficient Planning with Attention Forecasts for Training-Free Token Reduction

Official PyTorch implementation of the paper *LEAF: Latency-Budgeted Efficient Planning with Attention Forecasts for Training-Free Token Reduction* (under review).

## Overview

Training-free token reduction speeds up a frozen Vision Transformer by pruning or merging tokens, but its speed and accuracy depend on the schedule: in which blocks tokens are reduced, how many are kept and whether they are pruned or merged. LEAF plans this schedule for a latency budget measured on the target device. It probes each reduction step once on unlabelled images, fits a latency model to a few timed schedules, and solves the allocation exactly with a Lagrangian dynamic program. Tokens are ranked by present attention and a low-cost forecast of the attention of later blocks. No weight is trained or fine-tuned.

<p align="center"><img src="assets/figures/method_overview.png" width="100%"></p>

*Method overview.* (a) Single-step probes and a latency model fitted on the target device feed a Lagrangian dynamic program that meets the budget. (b) The schedule fixes the blocks that reduce tokens and the number kept after each. (c) Each reduction step scores tokens by present and forecast attention, then prunes the lowest-scoring ones and merges the next into their most similar kept tokens.

<p align="center"><img src="assets/figures/token_schedule_deit_b_10gmac.png" width="100%"></p>

*A planned token schedule.* LEAF on DeiT-B at a 10-GFLOPs budget: one pruning step followed by three merging steps reduce the patch tokens to 52. Each square is one surviving token; merged tokens show the mean colour of their source patches inside a coloured border, and removed positions are black.

## Main results

DeiT-B on ImageNet-1k (dense: 32.18 ms, 81.83 val, 70.95 V2), RTX 5060 Ti, batch 32, BF16. All methods are re-run on the same weights and timed in the same session. Except at DR8.7, every baseline point is a latency-matched pair of the paper.

| Budget | Method | Setting | GFLOPs | Latency (ms) ↓ | ImageNet val ↑ | ImageNet-V2 ↑ |
|---|---|---|---:|---:|---:|---:|
| DR8.7 | DiffRate | 8.7 GFLOPs | 8.74 | 18.81 | 79.11 | 67.44 |
| | **LEAF** | | 9.00 | **17.97** | **80.14** | **68.56** |
| DR10.0 | ToMe | r = 14 | 9.83 | 20.62 | 79.33 | 67.35 |
| | RAPID | r = 14 | 9.83 | 20.72 | 80.45 | 68.96 |
| | **LEAF** | | 10.30 | 20.67 | **80.78** | **69.45** |
| DR10.4 | One-More-Token | n = 100 | 11.26 | 21.73 | 79.36 | 67.94 |
| | ToMe | r = 13 | 10.37 | 21.70 | 79.99 | 68.14 |
| | ToMe+MLERP | r = 13 | 10.37 | 21.46 | 80.17 | 68.59 |
| | DiffRate | 10.0 GFLOPs | 9.99 | 21.49 | 80.66 | 69.40 |
| | **LEAF** | | 10.83 | 21.63 | **81.06** | **69.68** |
| DR12.5 | ToMe+MLERP | r = 8 | 13.11 | 26.75 | 81.31 | 70.16 |
| | ToFu | r = 8 | 13.11 | 26.52 | 81.47 | 70.16 |
| | DiffRate | 12.5 GFLOPs | 12.53 | 26.91 | **81.71** | **71.01** |
| | **LEAF** | | 13.11 | 26.77 | **81.71** | 71.00 |

GFLOPs of the baselines are counted with torch's FlopCounter on the built model. Results for the seven backbones, ten re-run baselines, CPU, Tesla T4 and CLIP ViT-B/16 are in the paper.

## Requirements

```
python   == 3.12
torch    == 2.14   # CUDA 13.0, with Triton
timm     == 1.0.30
open_clip          # only for CLIP (pip install -e '.[clip]')
```

```bash
git clone https://github.com/huynhcanhvien/LEAF.git && cd LEAF
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e .
```

## Data preparation

Each split is decoded once (Resize 256 bicubic, CenterCrop 224) into a uint8 cache under `data/cache/`. Downloading ImageNet requires accepting its licence on Hugging Face and an `HF_TOKEN` in `.env`.

```bash
leaf data download                     # ImageNet-1k shards -> data/imagenet_tar
leaf data prepare --split val          # 50,000 validation images
leaf data prepare --split calib_bal    # 10 training images per class; the planner probes 5,000 of them
leaf data prepare --split v2 --v2-tar imagenetv2-matched-frequency.tar.gz
```

## Evaluation

The released schedules are in [`schedules/leaf/`](schedules/README.md), one file per backbone. To evaluate one, pass the file with `--schedule` and a budget with `--key`; `leaf evaluate` prints the top-1 accuracy, the KL divergence to the dense model and the cost, and `leaf benchmark` the latency at batch 32; both print the paper's value in parentheses after the measured one, marked `paper`, so that a run can be checked against the paper. Budget keys:

- `DRx`: 0.97 × the measured latency of DiffRate's released schedule at x GFLOPs;
- `extra1`, `extra2`: below the fastest DiffRate schedule (`extra2` is faster);
- `dense0.xx`: a fraction of the dense latency (backbones without a released DiffRate schedule).

Accuracy reproduces exactly; the paper's latency is measured on an RTX 5060 Ti and depends on the device. `...` marks the time stamp and values that change from run to run.

<details>
<summary>DeiT-T</summary>

For `DeiT-T`, `--key` accepts `latency/{extra2, extra1, DR0.6, DR0.7, DR0.8, DR0.9, DR1.0}`. For example, at `DR0.8`:

```
leaf evaluate  --schedule schedules/leaf/deit_t.json --key latency/DR0.8 --split val
leaf benchmark --schedule schedules/leaf/deit_t.json --key latency/DR0.8 --batches 32
```
This should give:

```
... leaf evaluate | top-1 71.816% (paper 71.816%), KL ..., 0.88 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 4.089 ms (...)
```
</details>

<details>
<summary>DeiT-S</summary>

For `DeiT-S`, `--key` accepts `latency/{extra2, extra1, DR2.3, DR2.5, DR2.7, DR2.9, DR3.1}`. For example, at `DR2.9`:

```
leaf evaluate  --schedule schedules/leaf/deit_s.json --key latency/DR2.9 --split val
leaf benchmark --schedule schedules/leaf/deit_s.json --key latency/DR2.9 --batches 32
```
This should give:

```
... leaf evaluate | top-1 79.604% (paper 79.604%), KL ..., 3.02 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 7.928 ms (...)
```
</details>

<details>
<summary>DeiT-B</summary>

For `DeiT-B`, `--key` accepts `latency/{extra2, extra1, DR8.7, DR10.0, DR10.4, DR11.5, DR12.5}`. For example, at `DR10.0`:

```
leaf evaluate  --schedule schedules/leaf/deit_b.json --key latency/DR10.0 --split val
leaf benchmark --schedule schedules/leaf/deit_b.json --key latency/DR10.0 --batches 32
```
This should give:

```
... leaf evaluate | top-1 80.778% (paper 80.778%), KL ..., 10.30 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 20.669 ms (...)
```
</details>

<details>
<summary>ViT-S (AugReg)</summary>

For `ViT-S (AugReg)`, `--key` accepts `latency/{dense0.5, dense0.56, dense0.62, dense0.68, dense0.74, dense0.8, dense0.86}`. For example, at `dense0.74`:

```
leaf evaluate  --schedule schedules/leaf/augreg_s.json --key latency/dense0.74 --split val
leaf benchmark --schedule schedules/leaf/augreg_s.json --key latency/dense0.74 --batches 32
```
This should give:

```
... leaf evaluate | top-1 80.194% (paper 80.194%), KL ..., 2.68 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 7.243 ms (...)
```
</details>

<details>
<summary>ViT-B (AugReg)</summary>

For `ViT-B (AugReg)`, `--key` accepts `latency/{dense0.5, dense0.56, dense0.62, dense0.68, dense0.74, dense0.8, dense0.86}`. For example, at `dense0.62`:

```
leaf evaluate  --schedule schedules/leaf/augreg_b.json --key latency/dense0.62 --split val
leaf benchmark --schedule schedules/leaf/augreg_b.json --key latency/dense0.62 --batches 32
```
This should give:

```
... leaf evaluate | top-1 83.996% (paper 83.996%), KL ..., 9.47 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 19.362 ms (...)
```
</details>

<details>
<summary>ViT-B (MAE)</summary>

For `ViT-B (MAE)`, `--key` accepts `latency/{extra2, extra1, DR8.7, DR10.0, DR10.4, DR11.5}`. For example, at `DR10.0`:

```
leaf evaluate  --schedule schedules/leaf/mae_b.json --key latency/DR10.0 --split val
leaf benchmark --schedule schedules/leaf/mae_b.json --key latency/DR10.0 --batches 32
```
This should give:

```
... leaf evaluate | top-1 82.170% (paper 82.170%), KL ..., 10.05 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 19.965 ms (...)
```
</details>

<details>
<summary>ViT-L (MAE)</summary>

For `ViT-L (MAE)`, `--key` accepts `latency/{extra2, extra1, DR31.0, DR34.7, DR38.5, DR42.3, DR46.1}`. For example, at `DR38.5`:

```
leaf evaluate  --schedule schedules/leaf/mae_l.json --key latency/DR38.5 --split val
leaf benchmark --schedule schedules/leaf/mae_l.json --key latency/DR38.5 --batches 32
```
This should give:

```
... leaf evaluate | top-1 85.658% (paper 85.658%), KL ..., 39.20 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 73.480 ms (...)
```
</details>

<details>
<summary>ViT-B/16 at 384 px (AugReg)</summary>

For `ViT-B/16 at 384 px (AugReg)`, `--key` accepts `latency/{dense0.4, dense0.48, dense0.56, dense0.64, dense0.72, dense0.8}`. For example, at `dense0.48`: (build its 384-px cache first with `leaf data prepare --split val --side 384 --crop-pct 1.0 --out-dir data/cache384`)

```
LEAF_BACKBONES=leaf/backbones_vitb384.json leaf evaluate  --schedule schedules/leaf/augreg_b384.json --key latency/dense0.48 --split val --data-cache data/cache384
LEAF_BACKBONES=leaf/backbones_vitb384.json leaf benchmark --schedule schedules/leaf/augreg_b384.json --key latency/dense0.48 --batches 32
```
This should give:

```
... leaf evaluate | top-1 84.350% (paper 84.350%), KL ..., 23.78 GMAC, ...
... leaf benchmark | bs32 ... ms, paper 52.724 ms (...)
```
</details>

## Planning

From the released probes, a new latency or FLOPs budget is planned in seconds on the CPU:

```bash
P=schedules/leaf/planning/deit_b
leaf plan --backbone deit_b --probes $P/probes.json --groups $P/groups.json --salt $P/salt.json --budget-ms 19.5 --out runs/plans/deit_b.json
```

For a new backbone or device, `leaf search` runs the full pipeline (head grouping, probes, budgets, latency model, planning) and resumes if interrupted:

```bash
leaf search --backbone deit_s --workspace runs/search/deit_s --gpus 0,1
```

Every command has `--help`; see [docs/COMMANDS.md](docs/COMMANDS.md).

## Reproducing the paper

Every configuration evaluated in the paper, LEAF and baselines, is released with its measured accuracy and latency, and `release/LEAF_raw_results_v2.zip` contains the per-image results with a script that recomputes all statistical tests. See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the mapping from each table and figure to its schedules.

## Citation

If you use LEAF or this repository in your work, please cite:

```bibtex
@unpublished{huynh2026leaf,
  title  = {{LEAF}: Latency-Budgeted Efficient Planning with Attention Forecasts for Training-Free Token Reduction},
  author = {Huynh, Canh Vien and Phan, Minh Nhat and Pham, Nhat Khoa and Nguyen, Van Hieu},
  note   = {Under review},
  year   = {2026}
}
```

## Acknowledgements

This codebase builds on [timm](https://github.com/huggingface/pytorch-image-models) and the official implementations of [ToMe](https://github.com/facebookresearch/ToMe), [DiffRate](https://github.com/OpenGVLab/DiffRate), PiToMe, EViT, PPT and MCTF (`baselines/third_party/`). We thank the authors for releasing their code.

## License

Apache License 2.0. Vendored baseline code keeps its own licence; ToMe and PiToMe are CC BY-NC 4.0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
