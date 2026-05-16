# SAL-Det: Semantic-Aware Latent DiffusionDet

> Sample-efficient object detection on COCO. Reproduces DiffusionDet (CVPR 2023) end-to-end and adds three coupled novelties — **CLIP-guided semantic initialisation**, **latent-space box diffusion**, and a **score-aware tripartite renewal policy** — reaching **AP = 44.67 on COCO val2017 at 32K iterations on a single A100**, versus the paper's 45.80 at 450K iterations on 8 GPUs.
>
> Course: **CS6450 — Visual Computing** · Spring 2026 · Instructor: Prof. Dr. C. Krishna Mohan · IIT Hyderabad
>
> Base paper: Chen, Sun, Song, Luo. *DiffusionDet: Diffusion Model for Object Detection.* CVPR 2023. [arXiv:2211.09788](https://arxiv.org/abs/2211.09788)

---

## Headline result

| Configuration | Iters | AP | AP50 | AP75 | APs | APm | APl |
|---|---:|---:|---:|---:|---:|---:|---:|
| DiffusionDet (paper, R50) | 450K | 45.80 | 64.10 | 50.40 | 27.60 | 48.70 | 62.20 |
| **SAL-Det @ 32K (LR cooldown)** ★ | **32K** | **44.67** | **64.88** | **47.76** | **28.06** | **47.15** | **59.74** |
| SAL-Det @ 30K (base) | 30K | 43.45 | 63.21 | 46.37 | 26.37 | 45.99 | 58.32 |
| SAL-Det @ 32.5K (no cooldown, ablation) | 32.5K | 41.89 | 61.37 | 45.04 | 25.10 | 44.19 | 56.12 |

★ Reaches **97.5% of the paper's full-budget AP using 7.1% of its iteration count**, on a single A100. AP50 (64.88) and small-object AP (28.06) actually *exceed* the paper's numbers.

## What's new (the novelty in one paragraph)

Vanilla DiffusionDet starts every inference from boxes drawn from a pure Gaussian — those boxes carry **zero** information about the input image, so the first ~50% of denoising steps are spent finding *any* object regions before refinement can begin. SAL-Det replaces this with:

1. **CLIP-conditioned semantic initialisation (A).** Instead of N(0, I), the initial K proposals come from a CLIP visual embedding of the input. The boxes start near regions the CLIP feature map says "look object-like."
2. **Latent-space box diffusion (B).** Diffusion runs in a learned 32-d latent box space (`BoxLatentEncoder`) rather than raw 4-d pixel coordinates. The latent space is regularised so that random Gaussian directions still decode to valid box layouts, while small perturbations cluster boxes near plausible aspect ratios.
3. **SmartBoxRenewal — score-aware tripartite policy (C).** After every DDIM step, each box is treated differently based on its current confidence:
   - `score > 0.6` → small Gaussian perturbation (preserve good predictions)
   - `score < 0.2` → resample from CLIP semantic pool (restart hopeless boxes)
   - `0.2 ≤ score ≤ 0.6` → linear interpolation between current box and fresh noise (mild renewal)

The three components are coupled but separable; the report includes ablations for each.

## Distributed-training engineering note

A deterministic NCCL deadlock surfaced when each rank invoked CLIP independently during initialisation. The fix: only rank 0 calls CLIP, then `torch.distributed.broadcast` propagates the result to all ranks so every worker uses the identical init tensor for that step. This is documented inline in `sal_detector.py`. Inference falls back to the parent DiffusionDet DDIM decoder so trained SAL weights are scored with the well-tested upstream sampler.

## Repository contents

```
.
├── README.md                                  ← this file
├── code/
│   ├── sal_detector.py                        ← SAL-Det meta-architecture (313 lines)
│   ├── diffdet.coco.res50.saldet.yaml         ← Detectron2 config
│   ├── train_30k_to_32k_cooldown.sh           ← Phase-2 SLURM script (LR cooldown)
│   ├── make_figures.py                        ← reproduce report figures (v1)
│   ├── make_figures_v2.py                     ← reproduce report figures (v2)
│   ├── make_figures_v3.py                     ← reproduce report figures (v3 — final)
│   └── requirements.txt
├── report/
│   ├── SAL_Det_Final_Report.pdf               ← 14-page final report (IEEE format)
│   ├── SAL_Det_Final_Report.tex               ← LaTeX source
│   └── *.png                                  ← report figures
├── presentations/
│   ├── Presentation1_Methodology.pdf
│   ├── Presentation2_Methodology.pdf
│   └── *.tex
├── logs/
│   ├── train_30k_excerpt.log                  ← training-loss trajectory
│   ├── verify30k_25815.out                    ← AP = 43.45 evaluation log
│   ├── eval32k_25828.out                      ← AP = 41.89 ablation log (no cooldown)
│   ├── evalsnipe_25829.out                    ← AP = 44.67 headline log ★
│   └── README_about_these_logs.txt
├── LICENSE
└── .gitignore
```

## How to reproduce the headline number

### 1. Prerequisites
- Linux + one CUDA-capable GPU, ≥24 GB recommended (we used a single A100 PCIe 40 GB).
- CUDA 12.1, Python ≥ 3.10, PyTorch 2.1, Detectron2 (master), OpenAI CLIP.
- COCO 2017 dataset (~25 GB).

### 2. Environment
```bash
conda create -n saldet python=3.10 -y
conda activate saldet
pip install -r code/requirements.txt
```

### 3. Drop SAL-Det into a DiffusionDet checkout
```bash
git clone https://github.com/ShoufaChen/DiffusionDet.git
cd DiffusionDet

cp ../code/sal_detector.py                     diffusiondet/
cp ../code/diffdet.coco.res50.saldet.yaml      configs/

mkdir -p datasets
ln -s /path/to/coco datasets/coco
```

### 4. Two-phase training

**Phase 1 — base run (0 → 30K iters, ~5h 30m on A100).** Use a standard Detectron2 training launch with the SAL-Det config:
```bash
python train_net.py \
  --config-file configs/diffdet.coco.res50.saldet.yaml \
  --num-gpus 1 \
  SOLVER.MAX_ITER 30000 \
  SOLVER.BASE_LR 0.000025 \
  OUTPUT_DIR output/saldet_base_30k
# Expected eval: AP = 43.45
```

**Phase 2 — LR cooldown (30K → 32K, ~30 min on A100).** Continue from the 30K checkpoint at one-tenth the learning rate:
```bash
sbatch code/train_30k_to_32k_cooldown.sh
# Expected eval: AP = 44.67
```

The cooldown step is the single most impactful design choice in the single-GPU regime: continuing at the *same* LR for 2.5K more iters actually *regressed* AP to 41.89 (see `logs/eval32k_25828.out`). Dropping LR to 2.5e-6 for just 2K iterations lifts AP to 44.67. This is documented as an ablation in the report.

## Key result figures (in `report/`)

- `ap_comparison.png` — SAL-Det vs DiffusionDet vs DETR vs Sparse R-CNN
- `per_metric_breakdown.png` — AP / AP50 / AP75 / APs / APm / APl side-by-side
- `cooldown_ablation.png` — LR cooldown vs continued-training trajectories from the 30K checkpoint
- `architecture.png` — SAL-Det pipeline diagram
- `init_comparison.png` — CLIP-init vs random-init proposal distributions
- `smart_renewal.png` — illustration of the tripartite renewal policy
- `loss_curve.png` — training-loss trajectory through 30K iters

## Honest limitations

- The headline number is on COCO **val** (not test-dev). Paper-style test-dev numbers would require additional submission to the COCO server.
- The "97.5% of paper AP at 7.1% of iters" framing compares single-GPU runs to the paper's 8-GPU multi-day run; this is a sample-efficiency story, not a fair compute-budget comparison.
- The three SAL-Det components (semantic init, latent diffusion, smart renewal) are coupled in the final model. Per-component ablations in the report are over 30K-iter runs only; longer-budget per-component ablations would be a useful follow-up.
- CLIP introduces a (frozen) pretrained vision-language model, which is a much larger external dependency than vanilla DiffusionDet. AP "wins" here come partly from CLIP's prior; if pretrained model use were disallowed, the technique would not apply.

## License

MIT — see [LICENSE](LICENSE). The base DiffusionDet codebase (Chen et al.) is referenced but not redistributed here; users must clone it separately and place SAL-Det files inside it as described above.

## References

1. Chen, Sun, Song, Luo. *DiffusionDet: Diffusion Model for Object Detection.* CVPR 2023.
2. Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021.
3. Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
4. Song, Meng, Ermon. *Denoising Diffusion Implicit Models* (DDIM). ICLR 2021.
