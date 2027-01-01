#!/bin/bash
# 互作权重形式统计：残差分箱条件平均 + 离群回归检验（纯 CPU numpy/torch）
#SBATCH --job-name=kode_ifstat
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=01:00:00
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

python -u kernel_ode/scripts/stat_interaction_form.py \
  --run kernel_ode/results/run_base \
  --split kernel_ode/results/run_int_attn/split.json \
  --out kernel_ode/results/interaction_form
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
exit $rc
