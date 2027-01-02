#!/bin/bash
# F/R 画图对比：base_cauchy vs tanh_cauchy，--stages 1 2（阶段一+阶段二），
# test 4 航班 11/21/43/46、各自 stage2 最终模型，GPU 加速 rollout
# 画图前先跑 CUDA 探针：坏卡会在 is_available()/张量运算处卡住，探针失败即退出
#SBATCH --job-name=kode_fr_cmp
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=02:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.out
#SBATCH --error=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/slurm_%j.err
cd "$HOME/Neural-ODE"
nvidia-smi -L
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
export PYTHONUNBUFFERED=1
echo "CUDA_PROBE_START $(date +%H:%M:%S)"
python -u -c "import torch; print('torch', torch.__version__); print('cuda_avail', torch.cuda.is_available()); x = torch.randn(1024, 1024, device='cuda'); y = x @ x; torch.cuda.synchronize(); print('matmul_ok', float(y.sum()))"
rc0=$?
echo "CUDA_PROBE_END rc=$rc0"
if [ $rc0 -ne 0 ]; then
  echo "SBATCH_SCRIPT_END rc=$rc0 (cuda probe failed)"
  exit $rc0
fi
echo "=== base_cauchy F ==="
python -u kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run kernel_ode/results/run_base_cauchy --stages 1 2 \
  --flights 11 21 43 46 --device cuda
rc1=$?
echo "=== base_cauchy R ==="
python -u kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run kernel_ode/results/run_base_cauchy --stages 1 2 \
  --flights 11 21 43 46 --device cuda
rc2=$?
echo "=== tanh_cauchy F ==="
python -u kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run kernel_ode/results/run_tanh_cauchy --stages 1 2 \
  --flights 11 21 43 46 --device cuda
rc3=$?
echo "=== tanh_cauchy R ==="
python -u kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run kernel_ode/results/run_tanh_cauchy --stages 1 2 \
  --flights 11 21 43 46 --device cuda
rc4=$?
echo "SBATCH_SCRIPT_END rc=$((rc1+rc2+rc3+rc4))"
