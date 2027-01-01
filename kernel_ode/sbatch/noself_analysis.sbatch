#!/bin/bash
# noself 全套分析：三通道分解 + 核审问 + fp 消融 rollout + 两套轨迹指标（CPU）
#SBATCH --job-name=kode_noself
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=03:00:00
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
RUN=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_noself
python -u kernel_ode/scripts/decompose_channels.py --run "$RUN"
rc1=$?
python -u kernel_ode/scripts/probe_kernels.py --run "$RUN"
rc2=$?
python -u kernel_ode/scripts/rollout_nofp.py --run "$RUN"
rc3=$?
python -u kernel_ode/scripts/eval_traj.py \
  --traj-dir "$RUN/trajectories" \
  --out "$RUN/trajectories/metrics_traj.csv"
rc4=$?
python -u kernel_ode/scripts/eval_traj.py \
  --traj-dir "$RUN/trajectories_nofp" \
  --out "$RUN/trajectories_nofp/metrics_traj.csv"
rc5=$?
echo "SBATCH_SCRIPT_END rc=$((rc1+rc2+rc3+rc4+rc5))"
