#!/bin/bash
#SBATCH -J neode-s1s6
#SBATCH -p IAI_SLURM_3090
#SBATCH -w node003
#SBATCH --gres=gpu:1
#SBATCH -q singlegpu
#SBATCH -t 3-00:00:00
#SBATCH -o raw_ode/results/s1s6_slurm-%j.out
#SBATCH -e raw_ode/results/s1s6_slurm-%j.err

set -euo pipefail
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh
conda activate neuralode
cd "$HOME/Neural-ODE"
export PYTHONUNBUFFERED=1

RES=raw_ode/results/stage1_s6
mkdir -p "$RES"

echo "host=$(hostname) date=$(date '+%F %T')"
python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

FLIGHTS="11 21 43 46"
for W in 50 128 256; do
    echo "=== width $W start $(date '+%F %T') ==="
    python -u raw_ode/scripts/train_tracks.py --width "$W" --flights $FLIGHTS \
        --sample-per-flight 6 \
        --out "$RES/ckpt/width$W" --log "$RES/train_log_width$W.csv"
    python -u raw_ode/scripts/eval_tracks.py --width "$W" --flights $FLIGHTS \
        --ckpt "$RES/ckpt/width$W" --out "$RES"
    echo "=== width $W done $(date '+%F %T') ==="
done
echo "STAGE1_S6_DONE"
