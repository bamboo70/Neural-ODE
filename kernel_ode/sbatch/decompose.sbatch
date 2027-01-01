#!/bin/bash
# 三通道分解：teacher-forced 单帧分解统计（run_base 4 阶段 × 8 航班），CPU
#SBATCH --job-name=kode_decomp
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/decompose_channels.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
