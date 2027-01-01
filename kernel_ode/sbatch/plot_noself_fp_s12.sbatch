#!/bin/bash
# noself fp 版补 stage1（F 型 + R 型，stage1+2 × 4 航班），GPU
# stage2 重跑一遍是为了 CSV 完整（画图脚本每次重写整份 CSV）
#SBATCH --job-name=kode_plot_s1
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=03:00:00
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

NS=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_noself
rcsum=0

echo "==== noself F fp (stages 1 2) ===="
python -u kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run "$NS" --out "$NS/rollout_stages_data" \
  --stages 1 2 --flights 11 21 43 46 --device cuda
rc=$?; rcsum=$((rcsum + rc))
echo "==== F fp rc=$rc ===="

echo "==== noself R fp (stages 1 2) ===="
python -u kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run "$NS" --out "$NS/rollout_centroid" \
  --stages 1 2 --flights 11 21 43 46 --device cuda
rc=$?; rcsum=$((rcsum + rc))
echo "==== R fp rc=$rc ===="

echo "SBATCH_SCRIPT_END rc=$rcsum"
exit $rcsum
