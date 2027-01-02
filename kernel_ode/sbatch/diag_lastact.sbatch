#!/bin/bash
# tanh 收口预检：旧 cauchy stage2 ckpt 参数 + 新结构（末层隐层 tanh），
# 统计 h3/f 输出分布，判断训练分布是否落入 tanh 饱和区（CPU，无 gres）
#SBATCH --job-name=kode_lastact
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/diag_lastact.py \
  --run kernel_ode/results/run_base_cauchy --flights 11 21 43 46
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
