#!/bin/bash
#SBATCH --job-name=gsplat-smoke
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#
# Short 3DGS training run (simple_trainer default) on a COLMAP scene.
#
#   mkdir -p logs
#   hpc submit examples/smoke.sh
#   DATA_DIR=/path/to/colmap_scene hpc submit examples/smoke.sh
#
# Overrides: DATA_DIR (default $DATA_ROOT/mip360/garden)  ENV=<venv>
#            MAX_STEPS=<n>  DATA_FACTOR=<n>  RESULT_DIR=<dir>

set -euo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "$REPO/scripts/cluster_env.sh"
ENV="${ENV:-$PROJECT_WHEEL_ENV}"
: "${DATA_DIR:=$DATA_ROOT/mip360/garden}"
MAX_STEPS="${MAX_STEPS:-2000}"
DATA_FACTOR="${DATA_FACTOR:-4}"
RESULT_DIR="${RESULT_DIR:-results/smoke}"
cd "$REPO"

hpc_load_modules
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"

source "$ENV/bin/activate"

echo "== host $(hostname) start $(date +%T)"
echo "== data $DATA_DIR"
python -c "import gsplat, torch; print('torch', torch.__version__, '| gsplat', gsplat.__version__, '|', torch.cuda.get_device_name(0))"

# timeout: the trainer can block joining its DataLoader workers after the last
# step (see docs/CUDA12.md, "Long jobs that end at the walltime").
srun timeout -s TERM 600 python examples/simple_trainer.py default \
    --data_dir "$DATA_DIR" \
    --data_factor "$DATA_FACTOR" \
    --max_steps "$MAX_STEPS" \
    --eval_steps "$MAX_STEPS" \
    --disable_viewer \
    --result_dir "$RESULT_DIR"

echo "== stats =="
cat "$RESULT_DIR"/stats/val_step*.json 2>/dev/null || echo "(no eval stats found)"
echo "== done $(date +%T) =="
