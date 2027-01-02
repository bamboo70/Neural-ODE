#!/bin/bash
# δ 探针：tanh_cauchy final ckpt（no-δ）warm start + δ zero_init 恒等锚，短跑观测 mdelta/val 行为，
# 为全量训练定 λ/k 与早停协议。主探针 λ=0.1（默认）k=1.0（默认），判据预注册：
#   mdelta≈0（<0.01）→ δ 动不起来 → 升 k 或降 λ（备选网格 λ∈{0.03,0.1,0.3}×k∈{0.5,1.0}）
#   mdelta 0.5+ 且再现"误差>8m 后 conspecific 截断式压制"/val 劣于 no-δ 基线 → 升 λ 或 k→0.5
#   stage2 val_rmse 对照 no-δ 基线：tanh_cauchy best 4.919@100（p=4.73/c=5.10）
# 探针不跑 0a/0b（δ 恒等锚不需预热）；stage2 结束后自动 final_eval 写 8 航班轨迹，顺带查整段发散
#SBATCH --job-name=kode_dprobe
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --qos=singlegpu
#SBATCH --time=08:00:00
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
echo "=== delta probe stage1 (lambda=0.1 k=1.0, warm start tanh_cauchy ckpt2, 400 步) ==="
python -u kernel_ode/scripts/train.py --stage 1 --tag delta_probe --attn \
  --init-ckpt kernel_ode/results/run_tanh_cauchy/ckpt_stage2.pt \
  --kernel cauchy --sigma0 15.0 --stage1-steps 400
rc1=$?
if [ $rc1 -ne 0 ]; then
  echo "SBATCH_SCRIPT_END rc=$rc1 (probe stage1 failed)"
  exit $rc1
fi
echo "=== delta probe stage2 (warm start tanh_cauchy ckpt2, 300 步, 之后 final_eval) ==="
python -u kernel_ode/scripts/train.py --stage 2 --tag delta_probe --attn \
  --init-ckpt kernel_ode/results/run_tanh_cauchy/ckpt_stage2.pt \
  --kernel cauchy --sigma0 15.0 --stage2-steps 300
rc2=$?
echo "SBATCH_SCRIPT_END rc=$rc2"
exit $rc2
