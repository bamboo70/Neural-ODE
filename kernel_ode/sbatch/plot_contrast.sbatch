#!/bin/bash
# base/noself × fp/nofp 对照图（F 型 + R 型，均 stage2 × 4 航班），GPU
# base-fp 的四阶段全套已存在，本任务只补 stage2 对照矩阵
#SBATCH --job-name=kode_plot_ctr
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

BASE=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_base
NS=/ceph/home/chenxuanyu/Neural-ODE/kernel_ode/results/run_noself
STAGES="2"
FLIGHTS="11 21 43 46"
rcsum=0

run_one() {
  desc="$1"; shift
  echo "==== $desc ===="
  python -u "$@" --stages $STAGES --flights $FLIGHTS --device cuda
  rc=$?
  rcsum=$((rcsum + rc))
  echo "==== $desc rc=$rc ===="
}

# 1) base F nofp
run_one "base F nofp" kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run "$BASE" --out "$BASE/rollout_stages_data_nofp" --no-falcon
# 2) base R nofp
run_one "base R nofp" kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run "$BASE" --out "$BASE/rollout_centroid_nofp" --no-falcon
# 3) noself F fp
run_one "noself F fp" kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run "$NS" --out "$NS/rollout_stages_data"
# 4) noself F nofp
run_one "noself F nofp" kernel_ode/scripts/plot_rollout_demo4_data.py \
  --run "$NS" --out "$NS/rollout_stages_data_nofp" --no-falcon
# 5) noself R fp
run_one "noself R fp" kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run "$NS" --out "$NS/rollout_centroid"
# 6) noself R nofp
run_one "noself R nofp" kernel_ode/scripts/plot_rollout_centroid_demo4.py \
  --run "$NS" --out "$NS/rollout_centroid_nofp" --no-falcon

echo "SBATCH_SCRIPT_END rc=$rcsum"
exit $rcsum
