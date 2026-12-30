#!/bin/bash
#SBATCH -J recon_pipeline
#SBATCH -o /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/recon_pipeline_%j.out
#SBATCH -e /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/recon_pipeline_%j.err
#SBATCH --partition=tier2_cpu
#SBATCH --account=janine_bijsterbosch
#SBATCH --mem-per-cpu 16G
#SBATCH --cpus-per-task 16
#SBATCH -t 0-24:00:00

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

reconstructions=false


##############################
###  1. TRAIN + TEST       ###
##############################

cd "${repo_dir}/tools" || exit 1

if ! python3 ./recon_pipeline.py --config "${param_path}" --out_dir "${recon_dir}"; then
    echo "recon_pipeline.py failed; skipping resampling" >&2
    exit 1
fi



if [[ "${reconstructions}" == "true" ]]; then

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

        id="${full_sphere#*corr-}"
        id="${id%%-*}"

        if [[ "${id}" =~ ^[0-9]+$ ]]; then
            # hemisphere: recon_pipeline.py names each file after its stored label (0 = L, 1 = R)
            case "${full_sphere}" in
                *.L.shape.gii) hemi="L"; structure="CORTEX_LEFT" ;;
                *.R.shape.gii) hemi="R"; structure="CORTEX_RIGHT" ;;
                *) echo "no hemisphere in file name: ${full_sphere}" >&2; exit 1 ;;
            esac

            echo "Resampling ${full_sphere} (subject ${id}, hemisphere ${hemi})"
            subject_dir="${base_dir}/${id}/MNINonLinear/fsaverage_LR32k"
            from_sphere="${icos_dir}/ico-${ico_res}.${hemi}.surf.gii"
            to_sphere="${subject_dir}/${id}.${hemi}.sphere.32k_fs_LR.surf.gii"

            ## set the structure of the generated icosphere
            in_metric="${recon_dir}/${full_sphere}"
            wb_command -set-structure "${in_metric}" "${structure}"

            out_metric="${recon_dir}/${id}_${subject_no_id}_${type}_32k_fs.${hemi}.shape.gii"

            # resample from the icosphere back in to hcpya sphere
            # which you can then just display on brain surf
            wb_command -metric-resample "${in_metric}" "${from_sphere}" "${to_sphere}" BARYCENTRIC "${out_metric}"

            # bookkeeping
            mv "${in_metric}" "${ico_store}"

            cp "${subject_dir}/${id}.${hemi}.sphere.32k_fs_LR.surf.gii" "${surfaces}"
            cp "${subject_dir}/${id}.${hemi}.midthickness.32k_fs_LR.surf.gii" "${surfaces}"
            cp "${subject_dir}/${id}.${hemi}.inflated.32k_fs_LR.surf.gii" "${surfaces}"
        fi

    done

    ##############################
    ###  3. POSTGAME ANALYSIS  ###
    ##############################

    ## postgame_analysis.py finds the resampled original/reconstructed snapshot pairs in
    ## ${recon_dir} itself (high / median / low), adds per-vertex z-scored metrics over the
    ## whole test set (from bulk_data/), writes everything to ${recon_dir}/postgame/, and adds
    ## postgame.* columns to this run's row in the experiment log.

    if ! python3 "${repo_dir}/utils/postgame_analysis_copy.py" --recon_dir "${recon_dir}" --config "${param_path}"; then
        echo "postgame_analysis.py failed; see ${recon_dir}/postgame and the experiment log" >&2
        exit 1
    fi

    echo "Done. Reconstructions in ${recon_dir}"
fi