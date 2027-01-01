#!/bin/bash
# v2 互作权重形式统计：d_NN 条件分析 + 非参数权重拟合（收集 CPU/GPU 前向 + torch 拟合）
#SBATCH --job-name=kode_ifstat2
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1

python -u kernel_ode/scripts/stat_interaction_form2.py \
  --run kernel_ode/results/run_base \
  --ckpt ckpt_stage0a.pt \
  --split kernel_ode/results/run_int_attn/split.json \
  --out kernel_ode/results/interaction_form2 \
  --device cpu
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
exit $rc
