# Commands and repository notes

## Plan schedules for a new budget, device or backbone

**A new budget on the paper's setup** (CPU, seconds). `--budgets` with the released `budgets.json` reproduces every released schedule exactly.

```bash
P=schedules/leaf/planning/deit_b
leaf plan --backbone deit_b --probes $P/probes.json --groups $P/groups.json --salt $P/salt.json --budget-ms 19.5 --out runs/plans/deit_b.json
leaf plan --backbone deit_b --probes $P/probes.json --groups $P/groups.json --gmac 9.0 --out runs/plans/deit_b_gmac.json
```

**A new device or batch size.** The probes do not depend on the device, so only the timed workloads and the SALT fit are redone:

```bash
CUDA_VISIBLE_DEVICES=0 leaf time-workloads --backbone deit_b --batch 8 --workloads $P/salt_workloads.json --out runs/salt/deit_b_bs8.json
leaf fit-latency --backbone deit_b --timings runs/salt/deit_b_bs8.json --out runs/salt/deit_b_bs8_model.json
leaf plan --backbone deit_b --probes $P/probes.json --groups $P/groups.json --salt runs/salt/deit_b_bs8_model.json --budget-ms 6 --out runs/plans/deit_b_bs8.json
```

**A new backbone, GPU or grid: `leaf search`.** One command runs the whole search in a workspace folder:
- `group`: head groups of the forecast D;
- `probe`: single-station probes on 5,000 training images, sharded over the GPUs;
- `budgets`: anchor schedules timed on this GPU;
- `workloads`, `time`, `fit`: SALT fitted to timed workloads;
- `plan`: the Lagrangian DP at every budget.

```bash
leaf search --backbone deit_s --workspace runs/search/deit_s --gpus 0,1      # two GPUs: one probe shard per GPU
leaf search --backbone deit_s --workspace runs/search/deit_s --gpus 0        # one GPU
leaf search ... --dry-run                                                    # print the commands only
```

The workspace keeps every output:
- `groups.json`;
- `probes/`: a cache of every probe run, and `probes.json`;
- `budgets.json`;
- `salt_workloads.json`, `salt_timings.json` and `salt.json`;
- `schedules.json`, which works with `leaf schedules`, and with `leaf evaluate|benchmark --schedule`;
- `search.json`: the commands that were run.

A step whose output exists is skipped, so an interrupted search resumes where it stopped; `--redo STEP` runs a step again.

**Custom grids.**
- `--thetas` and `--alphas` set the planning grid (fractions such as `1/3` are allowed), and `--deltas` sets the probed token cuts.
- Probes are cached one by one in the workspace: rerunning with a larger grid probes only the new points.
- `leaf probe --prefix-cache` runs the blocks before the station once per block and reuses them for every probe at that block: the same results bit for bit (`tests/test_prefix_cache.py`), about 2.5–3× faster on a 24-block model; it keeps the tokens of the 5,000 images on the GPU (5.3 GB for CLIP ViT-L/14).
- `probes.json` keeps every grid probed in that workspace; the planner uses the grid of the current call.

**Budgets.** `leaf budgets` measures anchor schedules on this GPU (bs32, three interleaved rounds, each run warmed up) and derives the budgets as in the paper. `--anchors` chooses the anchors:
- `diffrate`: DiffRate's released schedule at each of its GMAC points, budget = 0.97 × its latency, plus `extra1` and `extra2` below the fastest. This is the default when DiffRate has schedules for the backbone.
- `dense`: fractions of the dense latency (the AugReg budgets). This is the default otherwise.
- `gmac --gmac-points 8 10 12`: LEAF schedules GMAC-planned at your points.
- `configs --anchor-configs FILE`: any configs.

`leaf search` also takes `--budgets FILE`, `--budget-ms ...` and `--gmac ...`.

**Latency model.**
- `leaf workloads` plans about 45 timing workloads from the probes: GMAC-planned schedules at eight GMAC points in five variants (M3, M0, no forecast, pruning only, merging only), plus DiffRate's schedules.
- `leaf time-workloads` times them, and `leaf fit-latency` fits SALT.
- `--salt FILE` reuses a model fitted on the same GPU; `--workloads FILE` times another set, for example the paper's `salt_workloads.json`.

**Timing protocol.** Probes may use every GPU. Timing steps (`budgets`, `time`) run on the first GPU of `--gpus` after the probes have finished, and every GPU command refuses a card that another process uses. Keep the machine free of other jobs while timing.

**Reusing the paper's probes.**
- The released probe tables (`schedules/leaf/planning/<bb>/probes.json`), head groups and SALT models let `leaf plan` reproduce every released schedule without a GPU (`schedules/README.md`); `leaf probe` measures the probes again.

The single steps are also commands (`leaf group-heads | probe | budgets | workloads | time-workloads | fit-latency | plan`); every one has `--help`.

**Other planning inputs of the paper.** `schedules/leaf/planning/<bb>/` also holds:
- `probes_m0.json`: probes with the M0 merge, for `leaf plan --operator M0`;
- `probes_seed251.json` and `probes_seed351.json`: other calibration draws, for DeiT-B, MAE-B and AugReg-S.

Planned with `--alphas 0 1/2 2/3 3/4`, they give the paper's M0-operator and calibration-seed ablation schedules exactly.

Backbones are defined in `leaf/backbones.py` (`SPECS`); a timm ViT with a class token needs one line. Every command has `--help`.

## Command reference

Every command is `leaf <command>` (or `python -m leaf <command>`) and has `--help`. GPU commands run on the card given by `CUDA_VISIBLE_DEVICES` and refuse a card that another process uses (`--allow-busy` overrides).

| Command | What it does | Device | Main options | Output |
|---|---|---|---|---|
| `backbones` | lists the registered backbones and the names `--backbone` accepts | CPU | `--json` | table |
| `data download` | ImageNet-1k WebDataset shards from Hugging Face (needs `HF_TOKEN`) | CPU | `--out` | `data/imagenet_tar/` |
| `data prepare` | decodes a split once into a uint8 cache | CPU | `--split {val,v2,calib,calib_bal,confirm}`, `--side`, `--crop-pct`, `--out-dir`, `--v2-tar` | `data/cache/<split>_<side>_u8.npy` |
| `data clip-text` | text embeddings of CLIP's zero-shot classifier | CPU/GPU | `--backbone clip_b16`, `--task`, `--device` | `data/cache/clip_text_*.npy` |
| `schedules` | lists the schedules of a file: budget, latency, accuracy, stations | CPU | `FILE`, `--key`, `--json` | table or JSON |
| `evaluate` | top-1, KL to the dense model and GMAC of one schedule on a split | GPU | `--schedule FILE --key KEY` or `--config JSON` or `--dense`; `--split`, `--batch`, `--data-cache`, `--out` | JSON line (with the paper's number when known) |
| `benchmark` | latency as one CUDA graph, interleaved rounds | GPU | target as above; `--batches`, `--rounds`, `--iters` | JSON line (with the paper's latency when known) |
| `search` | the whole pipeline in one workspace: group-heads → probe → budgets → workloads → time-workloads → fit-latency → plan; resumes | GPUs | `--backbone`, `--workspace`, `--gpus`, `--budgets` / `--budget-ms` / `--gmac`, `--salt`, `--thetas`, `--alphas`, `--deltas`, `--steps`, `--redo`, `--dry-run` | `<workspace>/schedules.json` and every intermediate file |
| `group-heads` | head groups of the forecast D on 1,024 calibration images | GPU | `--backbone`, `--out`, `--n` | `groups.json` |
| `probe` | single-station probes on the 5,000 calibration images | GPU | `--backbone`, `--groups`, `--out`, grids, `--shard i/n`, `--reuse` | `probes.json` and a run cache |
| `budgets` | times anchor schedules on this GPU and derives latency budgets | GPU | `--anchors {auto,diffrate,dense,gmac,configs}`, `--factor`, `--extras` | `budgets.json` |
| `workloads` | plans the timing workloads that SALT is fitted on | CPU | `--probes`, `--groups`, `--gmac-fractions` | `salt_workloads.json` |
| `time-workloads` | times the workloads on this GPU | GPU | `--workloads`, `--batch`, `--rounds` | `salt_timings.json` |
| `fit-latency` | fits SALT (non-negative least squares, ridge chosen by grouped cross-validation) | CPU | `--timings`, `--out` | `salt.json` |
| `plan` | the Lagrangian dynamic program under latency (SALT) or GMAC budgets | CPU | `--probes`, `--groups`, `--salt` with `--budget-ms` or `--budgets`, or `--gmac`; `--thetas`, `--alphas`, `--operator {M3,M0}` | `schedules.json` |

**Python API** (`leaf.api`): `load_schedule(file, key)` returns a schedule file and one entry (released files, schedule books and sealed plans); `load_backbone(name)` and `build_model(vit, spec, config)` build any configuration, LEAF or baseline; `LeafRunner(backbone, root).run(config, split)` evaluates it with caching (per-image `correct`, `pred` and `kl`). See [Use a released schedule](../README.md#evaluation).

## Repository layout

```text
leaf/                       the method (installable package, command `leaf`)
  backbones.py, backbones.json  frozen backbones (timm; official MAE weights; CLIP with its zero-shot head)
  model/                      the reduced ViT: stations, prune -> merge (M0, M3), the alpha score, Triton kernels
  forecast/                   forecast D: folded query-key forms, head groups, rank-r factors, Triton kernels
  planner/                    probes, separable surrogate, Lagrangian DP, budgets, GMAC planner
  latency/                    SALT, timing as one CUDA graph, GMAC counting
  evaluation/                 cached splits, evaluation runner, determinism, GPU coordination
  data/                       ImageNet download, cache builders, CLIP text embeddings
  api.py, cli.py              Python API and command line (`leaf --help`)
baselines/                  the re-run baselines; official code vendored in third_party/ with its licence
schedules/                  every schedule and sealed configuration of the paper (see schedules/README.md)
assets/                     schedule books (every schedule of the seven classifiers, with the paper's numbers) and README figures
release/                    LEAF_raw_results_v2.zip: per-image results, raw timings, reports and verify.py (CC BY 4.0)
data/real/                  ImageNet-ReaL labels; data/cache is created by `leaf data prepare`
tests/                      CPU and GPU checks (see tests/README.md)
```

## Names used in files and results

- **Configs.** Every config of the method has kind `pda`: stations scored by `(1 − α) z(log P) + α z(D)`, on top of `base` `pdm` (M3 merge), `pd` (M0 merge) or `extra_pdm` (the forecast and norm ablations).
- **Groups and arms of the main campaign:**
  - `leaf_alpha4/<budget>`: LEAF on the four-value α grid {0, ½, ⅔, ¾}, the paper's main campaign;
  - `ablation/<arm>/<budget>`;
  - `seed251|seed351/<budget>`: other calibration samples;
  - `ref/...`: baselines and references.
- **Ablation campaign groups** (the `campaign` and `source_key` fields of the schedule books):
  - `leaf` is the paper's method (all budgets on the seven-value α grid);
  - the other groups are `grid_theta`, `grid_theta_alpha`, `schedule_structure`, `shared_settings`, `forecast_only`, `alpha_grid`, `forecast_compression`, `probe_sample_size`, `theta_grid`, `final_station(_all)`, `fixed_station_count` and `surrogate_check`.
- **Budget ids.**
  - `DRx`: anchored at the released DiffRate schedule of x GMAC. The latency budget is 0.97 × its measured latency; the GMAC budget is its actual MACs.
  - `extra1`, `extra2`: faster than the fastest anchor (`extra2` is the faster).
  - `dense0.xx`: AugReg budgets, a fraction of the dense latency.
- **Operators.** M0 is the DiffRate merge, M3 the MLERP (norm-preserving) merge.

## Tests

```bash
python tests/test_leaf_cli.py          # CPU: planner and SALT reproduce the released schedules exactly
python tests/test_reduced_vit.py            # GPU: keeping all tokens reproduces the dense model
```

The full list is in [`tests/README.md`](../tests/README.md).

## Limitations

- **Devices.** All latencies come from one consumer GPU (RTX 5060 Ti), one desktop CPU and a Tesla T4. Another device needs its own SALT fit.
- **CLIP.** The paper uses CLIP ViT-B/16; CLIP ViT-L/14 is registered (`clip_l14`) but is not part of the paper.
- **Batch 1.** At batch 1, small models are launch-bound on this GPU, and no reduction method is faster than the dense model.
- **Approximations.** The planner relies on two approximations, the separable distortion surrogate and SALT. Neither is certified for the measured accuracy or latency.
- **GPU-only timing command.** `leaf time-workloads` and `leaf benchmark` time on CUDA only; the paper's CPU measurements are in `release/`. On the CPU, the α score uses the full-rank reference forecast.
- **Earlier variant.** LEAF-M0, the earlier variant compared in the paper, is released as schedules (`schedules/leaf_m0/`, `leaf_m0/` in the schedule books) that `leaf evaluate` and `leaf benchmark` run.
