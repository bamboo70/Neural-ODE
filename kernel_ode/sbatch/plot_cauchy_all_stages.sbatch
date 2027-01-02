#!/bin/bash
# 补画 run_base_cauchy 全四阶段 F+R（0a/0b/1/2），用 SiLU 旧版 model.py（tanh 改动前版本）
# 作业内临时替换 model.py，退出/被杀时 trap 恢复 tanh 版，避免污染后续 tanh 作业
#SBATCH --job-name=kode_bc_plot_all
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
cp kernel_ode/src/model.py kernel_ode/src/model_tanh.bak
cp kernel_ode/src/model_silu.bak kernel_ode/src/model.py
trap 'cp /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/src/model_tanh.bak /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/src/model.py; rm -f /ceph/home/chenxuanyu/Neural-ODE/kernel_ode/src/model_tanh.bak' EXIT TERM
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
python -u kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run kernel_ode/results/run_base_cauchy --stages 0a 0b 1 2 \
  --flights 11 21 43 46 --device cuda
rc1=$?
python -u kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run kernel_ode/results/run_base_cauchy --stages 0a 0b 1 2 \
  --flights 11 21 43 46 --device cuda
rc2=$?
echo "SBATCH_SCRIPT_END rc=$((rc1+rc2))"
