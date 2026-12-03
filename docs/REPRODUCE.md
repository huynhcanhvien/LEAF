# Reproducing the paper


There are two ways to check the paper, from quick to complete. Both need the evaluation caches of [Data preparation](../README.md#data-preparation) (`val` and `v2`; CLIP also needs its text embeddings, see [CLIP](#clip-zero-shot-imagenet-and-image-text-retrieval); ViT-B/16 at 384 px needs a 384-px cache, see below).

### Option 1: re-evaluate the schedules of the paper

Every configuration that the paper evaluated, LEAF and baselines alike, is in the repository with its stations, token counts, settings and head groups:

| Experiments of the paper | Schedule file (`--schedule`) |
|---|---|
| Seven ImageNet classifiers: every arm of the main comparison, equal GMAC, ablations and pricing, with the paper's numbers | `assets/schedules/<bb>.json` (schedule books) |
| LEAF's released schedules (Table 2) and their planning inputs | `schedules/leaf/<bb>.json`, `schedules/leaf/planning/<bb>/` |
| Sealed arms of each campaign (baselines included) | `schedules/main_comparison_plans/`, `gmac_planned/`, `latency_pricing/`, `low_budget_and_factorial/`, `horizon_norm_seed_ablation/`, `leaf_m0/` |
| CLIP ViT-B/16, ViT-B/16 at 384 px, and the revision experiments | `schedules/journal/<experiment>/<bb>/plans*.json` |

```bash
leaf schedules assets/schedules/deit_b.json | grep main/diffrate              # list the arms and pick a key
CUDA_VISIBLE_DEVICES=0 leaf evaluate  --schedule assets/schedules/deit_b.json --key main/diffrate/DR8.7 --split val
# {"top1": 79.11, ..., "gmac": 8.7399, "paper_top1": 79.11}
CUDA_VISIBLE_DEVICES=0 leaf evaluate  --schedule assets/schedules/deit_b.json --key leaf/latency/DR8.7 --split v2
CUDA_VISIBLE_DEVICES=0 leaf benchmark --schedule assets/schedules/deit_b.json --key leaf/latency/DR8.7
# {"ms_mean": {"32": ...}, "paper_ms_bs32": 17.974}
CUDA_VISIBLE_DEVICES=0 leaf evaluate  --schedule schedules/journal/clip_comparison/clip_b16/plans.json --key leaf/latency/DR8.7 --split val
```

- **Accuracy** reproduces exactly (BF16, batch 32, deterministic kernels); schedule books print the paper's number next to the measured one.
- **GMAC** is printed by `leaf evaluate`: the analytic count of Supplementary S2 for LEAF and dense, and torch's FlopCounter on the built model for the baselines, as in the paper (run it on a GPU; on the CPU the attention products are not counted).
- **Latency** is the paper's on an RTX 5060 Ti with the machine otherwise idle; on the same card, expect it within a few percent. Keep other jobs off the GPU while timing.
- `paper` in each book entry names the tables and figures that use it. Sealed plan files (`plans*.json`) carry no numbers; their per-image results are in `release/` (below).

**ViT-B/16 at 384 px** (577 tokens) is registered separately so that the 224-px campaigns are unchanged: prefix the commands with `LEAF_BACKBONES=leaf/backbones_vitb384.json`, build its cache once with `leaf data prepare --split val --side 384 --crop-pct 1.0 --out-dir data/cache384` (and `--split v2`), and pass `--data-cache data/cache384`, for example `LEAF_BACKBONES=leaf/backbones_vitb384.json leaf evaluate --schedule schedules/leaf/augreg_b384.json --key latency/dense0.48 --split val --data-cache data/cache384`.

**Per-image results and statistics.** `release/LEAF_raw_results_v2.zip` (33 MB, CC BY 4.0) holds the per-image correctness of every evaluated configuration (`runs_index.csv` lists top-1 per `config_sha`), the raw timings and the analysis reports. Unzip it and run `python verify.py` (Python and NumPy only): it recomputes every latency-paired McNemar/Holm test of the paper in about a second and compares it with the reports.

### Option 2: re-run the pipeline from the probes

For one backbone, `leaf search` runs the whole pipeline of the paper on your GPUs (see [Plan schedules](COMMANDS.md#plan-schedules-for-a-new-budget-device-or-backbone)): head groups, single-station probes on the 5,000 calibration images, budgets, SALT timing workloads and fit, and the Lagrangian dynamic program. Then evaluate and time the planned schedules:

```bash
P=schedules/leaf/planning/deit_b
leaf search --backbone deit_b --workspace runs/search/deit_b --gpus 0,1 --budgets $P/budgets.json   # the paper's budgets
leaf schedules runs/search/deit_b/schedules.json
CUDA_VISIBLE_DEVICES=0 leaf evaluate  --schedule runs/search/deit_b/schedules.json --key latency/DR8.7 --split val
CUDA_VISIBLE_DEVICES=0 leaf benchmark --schedule runs/search/deit_b/schedules.json --key latency/DR8.7
```

- **Cost.** Probing takes 1,917 forward passes over the 5,000 calibration images for a 12-block backbone, at most 2.7 GPU-hours on an RTX 5060 Ti, and 4,185 passes (16.5 GPU-hours) for ViT-L; 1,000 images give the same mean accuracy (Supplementary S5.7). Planning takes seconds on the CPU.
- **Exactness.** From the released probes, head groups and SALT models, `leaf plan` reproduces every released schedule exactly without a GPU (`tests/test_leaf_cli.py`). Re-measured probes differ in the last digits, which can change nearly tied schedules; the paper reports this sensitivity (Supplementary S5.7).
- **Latency on another device.** SALT is fitted per GPU and batch size, so a different card gives different budgets and schedules. With `--salt $P/salt.json` the planner uses the paper's RTX 5060 Ti model instead.
- **Baselines.** They are fixed grids, not searched: evaluate their sealed configurations as in Option 1.

The paper's protocol: every configuration, baseline grid points included, is sealed by hash before any validation or V2 evaluation; accuracy in BF16 at batch 32 with deterministic kernels; all configurations of a backbone timed in one session, interleaved over three rounds, with no other job on the machine; each schedule paired with the latency-nearest point of every family and compared with McNemar's test and Holm correction (`verify.py` above).

### Map of the paper

Where the schedules behind each result are, and how to check them (`--schedule FILE --key KEY` with `leaf evaluate | benchmark`; `leaf schedules FILE` lists the keys):

| Result in the paper | Schedules and configurations | Check |
|---|---|---|
| Table 2 and Fig. 2: latency-paired comparison, seven classifiers, 48 budgets | `assets/schedules/<bb>.json`: `leaf/latency/<budget>` (LEAF) and `main/<family>/<point>` (every baseline point) | `leaf evaluate`, `leaf benchmark`; pairs and tests: `verify.py` in `release/` |
| Table 3: equal GMAC | `leaf/gmac/<budget>` and `main/...` in the books; `schedules/gmac_planned/` | `leaf evaluate` prints the GMAC |
| Table 4: latency pricing (GPU batch 4/8, CPU, T4) | `latency_pricing/...` in the books; `schedules/latency_pricing/`, `schedules/journal/second_device/` | `leaf benchmark --batches 4 8 32` |
| Table 5: efficiency and station overhead | the DiffRate-budget schedules of the books | `leaf benchmark` |
| Table 6: CLIP ViT-B/16 | `schedules/journal/clip_comparison/clip_b16/plans*.json`; DiffRate's searched rates in `schedules/journal/diffrate_clip_search/` | `leaf evaluate --split val|v2`; retrieval R@1 in `release/` |
| Table 7 and Supplementary S5.6: ablations | `main_ablation/...`, `ablation/<group>/...`, `calibration_seed/...`, `horizon/...`, `low_budget/...` in the books | `leaf evaluate` |
| Section 6.1 and S5.11: ViT-B/16 at 384 px | `schedules/leaf/augreg_b384.json`, `schedules/journal/vitb384_comparison/` | see the 384-px note above |
| Appendix A: validity of the surrogate (180 random schedules) | `schedules/journal/surrogate_check/<bb>/plans.json` (with F, val KL, top-1) | `leaf evaluate --split half` gives F |
| Appendix B and S5.4: black-box search | `schedules/journal/search_baselines/` | `leaf evaluate` |
| S5.3: SALT below its timing range | `schedules/journal/salt_low_coverage/` | `leaf fit-latency`, `leaf plan` |
| S5.7: calibration-set size, out-of-domain probes | `schedules/journal/calib_size/`, `schedules/journal/probe_domain/`, `schedules/leaf/deit_b_coco_probes.json` | `leaf plan --probes ...` |
| S5.8: planner candidates checked on the measured KL | `schedules/journal/dp_verify/` | `leaf evaluate --split half` |
| S5.9: final-block station on average-pooled heads | `schedules/journal/avgpool_final_station/`, `schedules/journal/final_station_alpha7/` | `leaf evaluate` |
| Supplementary S2: per-station discount | `schedules/journal/station_discount/` | `leaf plan` |
| LEAF-M0, the earlier variant | `schedules/leaf_m0/`, `leaf_m0/...` in the books | `leaf evaluate` |

### CLIP: zero-shot ImageNet and image-text retrieval

`clip_b16` is OpenAI CLIP ViT-B/16 (timm `vit_base_patch16_clip_quickgelu_224.openai`). Its head is the zero-shot classifier (the projection, then a scaled cosine to the ImageNet class embeddings of its own text tower, 80 templates), so every command above works on it unchanged; LEAF is planned on the KL of the zero-shot distribution over the 5,000 calibration images.

```bash
pip install -e '.[clip]'                                   # open_clip, for the text tower
leaf data clip-text --backbone clip_b16                    # once: ImageNet classifier embeddings (add --device cuda on an idle card)
CUDA_VISIBLE_DEVICES=0 leaf evaluate --schedule schedules/journal/clip_comparison/clip_b16/plans.json --key leaf/latency/DR8.7 --split val
leaf search --backbone clip_b16 --workspace runs/search/clip_b16 --gpus 0,1 --budgets schedules/leaf/planning/clip_b16/budgets.json
```

The retrieval results of the paper (Flickr30k 1k and MS-COCO 5k test, Recall@1) are in `release/` (`correctness/clip_b16__*`).
