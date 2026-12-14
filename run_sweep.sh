#!/bin/bash
#SBATCH -J recon_sweep
#SBATCH -o /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/recon_sweep_%A_%a.out
#SBATCH -e /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/recon_sweep_%A_%a.err
#SBATCH --partition=tier2_cpu
#SBATCH --account=janine_bijsterbosch
#SBATCH --mem-per-cpu 12G
#SBATCH --cpus-per-task 8
#SBATCH -t 0-08:00:00
#SBATCH --array=0-7

## W&B sweep agents. Each array task is one agent that runs TRIALS_PER_TASK trials of
## tools/recon_pipeline.py --sweep (train + validate only) with hyperparameters chosen by
## the sweep controller on wandb.ai. The number of array tasks is how many run in parallel.
##
## Usage (after `wandb sweep ... config/sweep_recon.yml` printed a sweep id):
##   sbatch run_sweep.sh PersonomicsLab/new_project_1/<sweep_id>
##   sbatch --array=0-15 run_sweep.sh PersonomicsLab/new_project_1/<sweep_id>   # more agents
##
## Needs: `wandb login` done once on the cluster (key in ~/.netrc), and internet access to
## api.wandb.ai from the compute nodes.

sweep_id="$1"
if [[ -z "${sweep_id}" ]]; then
    echo "usage: sbatch run_sweep.sh <entity/project/sweep_id>" >&2
    exit 1
fi

# One 100-epoch trial already takes most of the 8 h limit; raise this only if trials are short.
TRIALS_PER_TASK=1

repo_dir="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder"

cd "${repo_dir}/tools" || exit 1

wandb agent --count "${TRIALS_PER_TASK}" "${sweep_id}"
