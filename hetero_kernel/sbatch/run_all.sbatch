#!/bin/bash
#SBATCH --partition=IAI_SLURM_3090
#SBATCH --job-name=hetero_kernel
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --qos=debug
#SBATCH --cpus-per-task=10
#SBATCH --time=1:00:00

set -u
module load miniconda3/23.5.2
source /cm/shared/apps/conda/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate neuralode
cd "$HOME/Neural-ODE" || exit 1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-10}"

LOGS=hetero_kernel/results/logs
mkdir -p "$LOGS"
echo "repo=$PWD python=$(command -v python)"
python -c "import numpy, scipy, matplotlib; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"

python -m unittest discover -s hetero_kernel/tests -v 2>&1 | tee "$LOGS/tests.log"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "tests failed, abort"
    exit 1
fi

run_one() {
    tag="$1"
    shift
    run="hetero_kernel/results/run_${tag}"
    echo "=== ${tag} ==="
    python hetero_kernel/scripts/fit.py --tag "$tag" --self "$@" \
        2>&1 | tee "$LOGS/fit_${tag}.log"
    if [ ! -f "$run/coeff.npz" ]; then
        echo "fit failed: ${tag}"
        return
    fi
    python hetero_kernel/scripts/eval.py --run "$run" 2>&1 | tee "$LOGS/eval_${tag}.log"
    python hetero_kernel/scripts/plot.py --run "$run" 2>&1 | tee "$LOGS/plot_${tag}.log" \
        || echo "plot failed: ${tag}"
}

for variant in V0 V1 V2; do
    v=$(echo "$variant" | tr 'A-Z' 'a-z')
    run_one "a1_${v}_den" --design A1 --variant "$variant" --steps 5 \
        --nbasis 12 --mu-grid=-6,-4,-2,0,2
    run_one "a1_${v}_ctl" --design A1 --variant "$variant" --steps 5 --nbasis 24
done
run_one a1_v0_ctl_k10 --design A1 --variant V0 --steps 10 --nbasis 24
echo "all runs finished"
