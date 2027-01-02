#!/bin/bash
# cauchy 版 F 型指标计算（CPU-only，无 gres）
#SBATCH --job-name=kode_bc_eval
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=debug
#SBATCH --time=00:30:00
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
python -u kernel_ode/scripts/eval_traj.py \
  --traj-dir /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base_cauchy/trajectories \
  --out /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base_cauchy/trajectories/metrics_traj.csv
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
