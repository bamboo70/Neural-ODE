#!/bin/bash
# 查询自项 alpha(s) 曲线（4 阶段 ckpt），CPU 即可
#SBATCH --job-name=kode_alpha
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=00:30:00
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
python -u kernel_ode/scripts/query_self_term.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
