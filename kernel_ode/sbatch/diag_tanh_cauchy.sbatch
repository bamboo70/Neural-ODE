#!/bin/bash
# tanh_cauchy 模型健康检查：21/38/32 爆炸验证（diag_explode）+ f 输出/σ 统计（diag_lastact），CPU-only
#SBATCH --job-name=kode_tc_diag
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
echo "=== DIAG_EXPLODE (21/38/32 爆炸验证) ==="
python -u kernel_ode/scripts/diag_explode.py \
  --run kernel_ode/results/run_tanh_cauchy --flights 21,38,32 --kernel cauchy
rc1=$?
echo "=== DIAG_LASTACT (f 输出 / h3 饱和 / sigma) ==="
python -u kernel_ode/scripts/diag_lastact.py \
  --run kernel_ode/results/run_tanh_cauchy --flights 11 21 43 46
rc2=$?
echo "SBATCH_SCRIPT_END rc1=$rc1 rc2=$rc2"
