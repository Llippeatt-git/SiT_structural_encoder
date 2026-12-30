#!/bin/bash

#SBATCH -J resampling_meshes
#SBATCH -o /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/back_to_gifti_%j.out
#SBATCH -e /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/back_to_gifti_%j.err
#SBATCH --partition=tier2_cpu
#SBATCH --account=janine_bijsterbosch 
#SBATCH --mem-per-cpu 6G
#SBATCH --cpus-per-task 2
#SBATCH -t 0-02:00:00

## Export the highest / median / lowest correlation test subjects of a trained model (original
## and reconstruction) and resample them from ico-6 to each subject's 32k_fs_LR sphere.
##
## Subjects can be left or right hemispheres: recon_save_as_gifti.py reads the hemisphere from
## the stored labels (0 = L, 1 = R) and puts it in each file name (.L.shape.gii / .R.shape.gii).
## Everything below follows the file name.
##
## Usage: edit the two paths below, or pass them:
##   sbatch reinflate_recon.sh <recon_dir> <model_path>


## user specified
recon_dir="${1:-/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/utils/second_trial_with_record}"
model_path="${2:-/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/SiT/2026-12-29-16:18:31-epoch_100-LR_0.0003-dims_192-optim_AdamW}"


## should be constant
repo_dir="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder"
base_dir="/ceph/chpc/rcif_datasets/hcpya/S1200"
icos_dir="${repo_dir}/surfaces"

ico_res=6
type="corrThickness"
expected=6     # high / median / low, original + reconstructed

if ! python3 "${repo_dir}/utils/testing/recon_save_as_gifti.py" --out_dir "${recon_dir}" --model_dir "${model_path}"; then
    echo "recon_save_as_gifti.py failed; skipping resampling" >&2
    exit 1
fi


ico_store="${recon_dir}/original_icos"
surfaces="${recon_dir}/surfaces"
mkdir -p "${ico_store}" "${surfaces}"


## root to pull shape data from
module load workbench

done_count=0

for in_metric in "${recon_dir}"/*.shape.gii; do

    # e.g. original_high_corr-100307-R.R.shape.gii
    full_sphere=$(basename "${in_metric}")

    subject_no_id="${full_sphere%%-*}"

    id="${full_sphere#*corr-}"
    id="${id%%-*}"

    # skips files that are already resampled (their names have no "corr-<id>-")
    [[ "${id}" =~ ^[0-9]+$ ]] || continue

    case "${full_sphere}" in
        *.L.shape.gii) hemi="L"; structure="CORTEX_LEFT" ;;
        *.R.shape.gii) hemi="R"; structure="CORTEX_RIGHT" ;;
        *) echo "no hemisphere in file name: ${full_sphere}" >&2; exit 1 ;;
    esac

    echo "Resampling ${full_sphere} (subject ${id}, hemisphere ${hemi})"

    subject_dir="${base_dir}/${id}/MNINonLinear/fsaverage_LR32k"
    from_sphere="${icos_dir}/ico-${ico_res}.${hemi}.surf.gii"
    to_sphere="${subject_dir}/${id}.${hemi}.sphere.32k_fs_LR.surf.gii"
    out_metric="${recon_dir}/${subject_no_id}_${id}_${type}_32k_fs.${hemi}.shape.gii"

    # set the structure of the generated icosphere, then resample it back in to the hcpya
    # sphere, which you can then just display on brain surf
    wb_command -set-structure "${in_metric}" "${structure}" || exit 1
    wb_command -metric-resample "${in_metric}" "${from_sphere}" "${to_sphere}" BARYCENTRIC "${out_metric}" || exit 1

    # bookkeeping
    mv "${in_metric}" "${ico_store}"

    for surface in sphere midthickness inflated; do
        cp "${subject_dir}/${id}.${hemi}.${surface}.32k_fs_LR.surf.gii" "${surfaces}" || exit 1
    done

    done_count=$((done_count + 1))
done

if [[ "${done_count}" -ne "${expected}" ]]; then
    echo "expected ${expected} files to resample, got ${done_count}; check ${recon_dir}" >&2
    exit 1
fi

echo "Done. ${done_count} files resampled in ${recon_dir}"
