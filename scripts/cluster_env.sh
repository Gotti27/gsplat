# shellcheck shell=bash
# Cluster-side project environment hook.
#
# No user, cluster, account, or absolute workspace paths belong in this file.
# The launcher passes cluster/project values at submit time (sbatch --export):
#   CLUSTER, PROJECT_WHEEL_ENV, PROJECT_SRC_ENV, PROJECT_TEST_ENV, DATA_ROOT,
#   HPC_MODULES (semicolon-separated module names).
#
# Source from a job script after REPO is set:
#   source "$REPO/scripts/cluster_env.sh"

CLUSTER="${CLUSTER:-${HPC_CLUSTER:-local}}"
: "${PROJECT_WHEEL_ENV:=$REPO/envs/gs}"
: "${PROJECT_SRC_ENV:=$REPO/envs/gs}"
: "${PROJECT_TEST_ENV:=$PROJECT_WHEEL_ENV}"
: "${DATA_ROOT:=$REPO/data}"
export CLUSTER PROJECT_WHEEL_ENV PROJECT_SRC_ENV PROJECT_TEST_ENV DATA_ROOT
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"

# Load modules listed in HPC_MODULES; no-op if unset or `module` is absent.
hpc_load_modules() {
    command -v module >/dev/null 2>&1 || return 0
    [[ -n "${HPC_MODULES:-}" ]] || return 0
    module purge || true
    local m
    local -a mods
    IFS=';' read -ra mods <<< "$HPC_MODULES"
    for m in "${mods[@]}"; do
        if [[ -n "$m" ]]; then
            module load "$m" || true
        fi
    done
}
