#!/bin/bash
#SBATCH --job-name=sal_cooldown
#SBATCH --partition=cse-gpu-all
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/u/student/2025/cs25mtech11028/logs/cooldown_%j.out

# ============================================================
# SAL-Det LR-cooldown fine-tune :  30 K -> 32 K
# ============================================================
# Phase 2 of the two-phase pipeline.  Loads the 30K checkpoint
# and continues for 2 000 more iterations at *one-tenth* of the
# original LR (2.5e-5 -> 2.5e-6).  This single change improved
# the headline AP from 43.45 (30K) to 44.67 (32K) — see the
# ablation slide in the 3rd presentation.
#
# Empirical observation: continued training at the SAME LR for
# 2.5K extra iters actually *regressed* AP to 41.89 — so the
# cooldown is essential, not optional, in the single-GPU regime.
# ============================================================

source /share/apps/anaconda3/2025.06/etc/profile.d/conda.sh
conda activate saldet
module load cuda/12.1v_ubuntu22.04

cd /u/student/2025/cs25mtech11028/DiffusionDet

START=output/saldet_base_30k/model_final.pth
OUT=output/saldet_sniper2     # "sniper2" = LR-sniper run #2
mkdir -p $OUT
cp $START $OUT/start.pth

echo "==========================================================="
echo "SAL-Det LR cooldown : 30K -> 32K   (LR 2.5e-5 -> 2.5e-6)"
echo "Started:  $(date)"
echo "Source:   $START"
echo "Out:      $OUT"
echo "==========================================================="

DETECTRON2_DATASETS=$PWD/datasets python train_net.py \
  --config-file configs/diffdet.coco.res50.saldet.yaml \
  --num-gpus 1 \
  MODEL.WEIGHTS $OUT/start.pth \
  SOLVER.MAX_ITER 2000 \
  SOLVER.IMS_PER_BATCH 4 \
  SOLVER.BASE_LR 0.0000025 \
  SOLVER.STEPS "()" \
  SOLVER.WARMUP_ITERS 0 \
  SOLVER.WARMUP_FACTOR 1.0 \
  SOLVER.AMP.ENABLED True \
  SOLVER.CHECKPOINT_PERIOD 500 \
  DATALOADER.NUM_WORKERS 2 \
  OUTPUT_DIR $OUT

echo "Cooldown done — running final eval..."

DETECTRON2_DATASETS=$PWD/datasets python train_net.py \
  --config-file configs/diffdet.coco.res50.saldet.yaml \
  --eval-only --num-gpus 1 \
  MODEL.WEIGHTS $OUT/model_final.pth \
  OUTPUT_DIR $OUT/eval_32k

echo "==========================================================="
echo "ALL DONE at $(date)"
grep "copypaste" /u/student/2025/cs25mtech11028/logs/cooldown_${SLURM_JOB_ID}.out | tail -1
echo "==========================================================="
