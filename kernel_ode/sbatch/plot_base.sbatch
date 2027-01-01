#!/bin/bash
# run_base F/R 轨迹图：F 型 + R 型（各 4 阶段 × 4 航班），GPU
#SBATCH --job-name=kode_plot_base
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH -w node010
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
rc=$?
if [ $rc -ne 0 ]; then
  echo "SBATCH_SCRIPT_END rc=$rc (F plot failed)"
  exit $rc
fi
python -u kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
rc=$?
echo "SBATCH_SCRIPT_END rc=$rc"
