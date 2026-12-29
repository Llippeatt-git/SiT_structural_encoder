#!/bin/bash
#SBATCH -J recon_sweep
#SBATCH -o /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/sweep_batch/recon_sweep_%A_%a.out
#SBATCH -e /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/sweep_batch/recon_sweep_%A_%a.err
#SBATCH --partition=tier2_cpu
#SBATCH --account=janine_bijsterbosch
#SBATCH --mem-per-cpu 16G
#SBATCH --cpus-per-task 16
#SBATCH -t 0-12:00:00

## W&B sweep for tools/recon_pipeline.py --sweep, in one script with two modes.
##
## 1. New sweep (no argument):
##      sbatch run_sweep.sh            (or: bash run_sweep.sh   on a login node, which is faster)
##    creates the sweep from config/sweep_recon.yml, writes its id to logs/batch/sweep_ids.txt,
##    then submits this same script as a job array of N_AGENTS agents with that id.
##
## 2. Agents for an existing sweep (sweep id given), e.g. to add more agents later:
##      sbatch --array=0-7 run_sweep.sh PersonomicsLab/new_project_1/<sweep_id>
##    Each array task is one agent that runs TRIALS_PER_TASK trials.
##
## Needs: `wandb login` done once on the cluster (key in ~/.netrc), and internet access to
## api.wandb.ai from wherever this runs.

set -euo pipefail

ENTITY="PersonomicsLab"
PROJECT="new_project_1"
N_AGENTS=8            # parallel agents (array size) for a new sweep
TRIALS_PER_TASK=1     # one 100-epoch trial already takes most of the 8 h limit

repo_dir="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder"
sweep_config="${repo_dir}/config/sweep_recon.yml"
id_log="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/sweep_ids.txt"

sweep_id="${1:-}"

##############################
###  MODE 1: CREATE SWEEP  ###
##############################

if [[ -z "${sweep_id}" ]]; then

    if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
        # an array task without an id would create one sweep per task
        echo "array tasks need a sweep id: sbatch --array=... run_sweep.sh <entity/project/sweep_id>" >&2
        exit 1
    fi

    # wandb.sweep() returns the bare id; its own log lines go to stderr, so stdout's last
    # line is the id
    new_id=$(python3 - "${sweep_config}" "${ENTITY}" "${PROJECT}" <<'EOF' | tail -n 1
import sys, yaml, wandb
cfg_path, entity, project = sys.argv[1:4]
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)
print(wandb.sweep(cfg, entity=entity, project=project))
EOF
)

    if [[ -z "${new_id}" ]]; then
        echo "could not create the sweep (see the wandb error above)" >&2
        exit 1
    fi

    sweep_id="${ENTITY}/${PROJECT}/${new_id}"
    echo "Created sweep ${sweep_id}"
    echo "https://wandb.ai/${sweep_id%/*}/sweeps/${new_id}"
    echo "$(date +%Y-%m-%d-%H%M%S) ${sweep_id}" >> "${id_log}"

    # submit this script again from the repo (under sbatch, $0 is a spool copy)
    sbatch --array=0-$((N_AGENTS - 1)) "${repo_dir}/run_sweep.sh" "${sweep_id}"
    exit 0
fi

##############################
###  MODE 2: RUN AGENT     ###
##############################

cd "${repo_dir}/tools"

echo "Agent ${SLURM_ARRAY_TASK_ID:-0} for sweep ${sweep_id}"
wandb agent --count "${TRIALS_PER_TASK}" "${sweep_id}"
