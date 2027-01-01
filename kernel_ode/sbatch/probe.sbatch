#!/bin/bash
# 核审问 probe + fp 消融 rollout（run_base），CPU
#SBATCH --job-name=kode_probe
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
python -u kernel_ode/scripts/probe_kernels.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
rc1=$?
python -u kernel_ode/scripts/rollout_nofp.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
rc2=$?
python -u kernel_ode/scripts/eval_traj.py \
  --traj-dir /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories \
  --out /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories/metrics_traj.csv
rc3=$?
python -u kernel_ode/scripts/eval_traj.py \
  --traj-dir /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories_nofp \
  --out /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories_nofp/metrics_traj.csv
rc4=$?
echo "SBATCH_SCRIPT_END rc=$((rc1+rc2+rc3+rc4))"
