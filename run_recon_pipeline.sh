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
recon_dir="${recons_root}/$(date +%Y-%m-%d-%H%M%S)_job${SLURM_JOB_ID:-local}"

## should be constant
base_dir="/ceph/chpc/rcif_datasets/hcpya/S1200"
icos_dir="${repo_dir}/surfaces"

ico_res=6
from_sphere_L="${icos_dir}/ico-${ico_res}.L.surf.gii"
#ico_R="${icos_dir}/ico-${ico_res}.R.surf.gii"


##############################
###  1. TRAIN + TEST       ###
##############################

cd "${repo_dir}/tools" || exit 1

if ! python3 ./recon_pipeline.py --config "${param_path}" --out_dir "${recon_dir}"; then
    echo "recon_pipeline.py failed; skipping resampling" >&2
    exit 1
fi


##############################
###  2. RESAMPLE TO 32k    ###
##############################

ico_store="${recon_dir}/original_icos"
surfaces="${recon_dir}/surfaces"
mkdir -p "${ico_store}" "${surfaces}"

module load workbench

type="corrThickness"

for file in "${recon_dir}"/*; do

    # skip folders (bulk_data, recons_snapshot, original_icos, surfaces)
    [[ -f "${file}" ]] || continue

    full_sphere=$(basename "$file")

    subject_no_id="${full_sphere%%-*}"

    id="${full_sphere#*subj-}"
    id="${id%%-*}"

    if [[ "${id}" =~ ^[0-9]+$ ]]; then
        echo "Resampling ${full_sphere} (subject ${id})"
        to_sphere_L="${base_dir}/${id}/MNINonLinear/fsaverage_LR32k/${id}.L.sphere.32k_fs_LR.surf.gii"

        ## set the structure of the generated icosphere
        in_metric="${recon_dir}/${full_sphere}"
        wb_command -set-structure "${in_metric}" CORTEX_LEFT

        out_metric="${recon_dir}/${subject_no_id}_${id}_${type}_32k_fs.L.shape.gii"

        # resample from the icosphere back in to hcpya sphere
        # which you can then just display on brain surf
        wb_command -metric-resample "${in_metric}" "${from_sphere_L}" "${to_sphere_L}" BARYCENTRIC "${out_metric}"

        # bookkeeping
        mv "${in_metric}" "${ico_store}"

        cp "${base_dir}/${id}/MNINonLinear/fsaverage_LR32k/${id}.L.sphere.32k_fs_LR.surf.gii" "${surfaces}"
        cp "${base_dir}/${id}/MNINonLinear/fsaverage_LR32k/${id}.L.midthickness.32k_fs_LR.surf.gii" "${surfaces}"
        cp "${base_dir}/${id}/MNINonLinear/fsaverage_LR32k/${id}.L.inflated.32k_fs_LR.surf.gii" "${surfaces}"
    fi

done

##############################
###  3. POSTGAME ANALYSIS  ###
##############################

## recon_pipeline.py saves one subject per correlation level (high / median / low), and the
## loop above resamples each to:
##   original_<level>_correlation_subj_<id>_<type>_32k_fs.L.shape.gii
##   reconstructed_<level>_correlation_subj_<id>_<type>_32k_fs.L.shape.gii
## Below, each original/reconstructed pair is fed to postgame_analysis.py.

########################## TODO : streamline this process

postgame_failed=0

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

echo "Done. Reconstructions in ${recon_dir}"

# non-zero exit if any postgame step failed, so it shows up in sacct
exit ${postgame_failed}
