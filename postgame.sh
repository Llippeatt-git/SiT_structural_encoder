#!/bin/bash
#SBATCH -J recon_pipeline
#SBATCH -o /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/recon_pipeline_%j.out
#SBATCH -e /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/recon_pipeline_%j.err
#SBATCH --partition=tier2_cpu
#SBATCH --account=janine_bijsterbosch
#SBATCH --mem-per-cpu 12G
#SBATCH --cpus-per-task 8
#SBATCH -t 0-08:00:00

## End-to-end reconstruction pipeline (replaces launchpad.sh + utils/reinflate_recon.sh):
##   1. tools/recon_pipeline.py trains the SiT, tests the best model, and writes the
##      high/median/low reconstructions as ico-6 .shape.gii files into ${recon_dir}.
##      One row (hparams + train + test metrics) goes to the experiment log CSV.
##   2. wb_command resamples those .shape.gii files from ico-6 back to each subject's
##      HCP-YA 32k_fs_LR sphere so they can be displayed on the brain surface.

repo_dir="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder"

## user specified
param_path="${repo_dir}/config/hparams_recon.yml"
recons_root="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/SiT/recons"

# one folder per job, so reruns never overwrite each other (out_dir is also in the experiment log)
recon_dir="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/SiT/recons/2026-12-01-111634_job8428303"

##############################
###  3. POSTGAME ANALYSIS  ###
##############################

## recon_pipeline.py saves one subject per correlation level (high / median / low), and the
## loop above resamples each to:
##   original_<level>_correlation_subj_<id>_<type>_32k_fs.L.shape.gii
##   reconstructed_<level>_correlation_subj_<id>_<type>_32k_fs.L.shape.gii
## Each original/reconstructed pair is fed to postgame_analysis.py.

postgame_failed=0

type="corrThickness"
for level in high median low; do
    for origin in "${recon_dir}/original_${level}_correlation_subj_"*"_${type}_32k_fs.L.shape.gii"; do
        # glob matched nothing for this level
        [[ -f "${origin}" ]] || { echo "No resampled original for level '${level}'; skipping" >&2; continue; }

        recons="${recon_dir}/reconstructed_${origin#${recon_dir}/original_}"

        if [[ ! -f "${recons}" ]]; then
            echo "Missing reconstruction for $(basename "${origin}"); skipping" >&2
            postgame_failed=1
            continue
        fi

        echo "Postgame analysis: ${level} correlation subject ($(basename "${origin}"))"
        if ! python3 "${repo_dir}/utils/postgame_analysis.py" --origin "${origin}" --recon "${recons}"; then
            echo "postgame_analysis.py failed for ${level} correlation subject" >&2
            postgame_failed=1
        fi
    done
done

# non-zero exit if any postgame step failed, so it shows up in sacct
exit ${postgame_failed}
