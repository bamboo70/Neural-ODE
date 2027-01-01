#!/bin/bash
# base 版对照指标补跑：对 run_base 已有 rollout 轨迹算 F 型 metrics（CPU-only，无 gres，可与 GPU 训练并行）
#SBATCH --job-name=kode_base_eval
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
  --traj-dir /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories \
  --out /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories/metrics_traj.csv
rc1=$?
python -u kernel_ode/scripts/eval_traj.py \
  --traj-dir /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories_nofp \
  --out /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base/trajectories_nofp/metrics_traj.csv
rc2=$?
echo "SBATCH_SCRIPT_END rc=$((rc1+rc2))"
