#!/bin/bash
#SBATCH -J resample_roundtrip
#SBATCH -o /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/resample_roundtrip_%j.out
#SBATCH -e /ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/batch/resample_roundtrip_%j.err
#SBATCH --partition=tier2_cpu
#SBATCH --account=janine_bijsterbosch
#SBATCH --mem-per-cpu 4G
#SBATCH --cpus-per-task 1
#SBATCH -t 0-00:30:00

## Resampling round-trip test for ONE subject, no model involved.
##   1. utils/testing/single_subject_downsample.py prepare:
##        ico-6 input -> ico-2 patch space [C, 320, 153] -> (demean) -> back to ico-6 with each
##        export mode (lucas / samuel, via the same utils.py functions recon_pipeline.py uses).
##        Writes control_ico6 (the reference), lucas_ico6, samuel_ico6 and roundtrip_ico6.csv.
##        With demean=1 the subject is demeaned exactly as in training (against the train set's
##        vertex mean map); control_ico6 is then the demeaned subject and raw_ico6 the raw input.
##   2. wb_command resamples every ico-6 file to the subject's 32k_fs_LR sphere (brain space),
##        exactly as run_recon_pipeline.sh step 2 does.
##   3. utils/testing/single_subject_downsample.py compare:
##        compares the 32k files (each mode vs control, lucas vs samuel) and writes roundtrip_32k.csv.
## If both modes match the control exactly, any difference seen after training comes from
## the model, not from the resampling.
##
## Usage: sbatch utils/testing/single_subject.sh [subject_id] [demean]
##        subject_id default 101107; demean = 1 to demean (default 0, raw thickness)
## Demeaned maps are centred on 0 (SD units): view with a diverging palette (e.g. ROY-BIG-BL).

repo_dir="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder"

## user specified
param_path="${repo_dir}/config/hparams_recon.yml"
subject="${1:-101107}"
demean="${2:-0}"   # 1 = demean the subject as in training (uses config data.path_to_workdir/train_L_data.npy)
data_path="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/HCP_YA"   # contains resampled_icos/
tests_root="/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/logs/SiT/resample_tests"

# one folder per job, so reruns never overwrite each other
demean_flag=""
suffix=""
if [[ "${demean}" == "1" ]]; then
    demean_flag="--demean"
    suffix="_demeaned"
fi
out_dir="${tests_root}/$(date +%Y-%m-%d-%H%M%S)_job${SLURM_JOB_ID:-local}_subj${subject}${suffix}"

## should be constant
base_dir="/ceph/chpc/rcif_datasets/hcpya/S1200"
icos_dir="${repo_dir}/surfaces"
native_dir="${base_dir}/${subject}/MNINonLinear/fsaverage_LR32k"

ico_res=6
from_sphere_L="${icos_dir}/ico-${ico_res}.L.surf.gii"
to_sphere_L="${native_dir}/${subject}.L.sphere.32k_fs_LR.surf.gii"

set -o pipefail
mkdir -p "${out_dir}" || exit 1
echo "Subject ${subject} (demean=${demean}) -> ${out_dir}"


##############################
###  1. PATCH + UNPATCH    ###
##############################

cd "${repo_dir}/utils/testing" || exit 1

if ! python3 ./single_subject_downsample.py prepare --config "${param_path}" --out_dir "${out_dir}" \
        --subject "${subject}" --data_path "${data_path}" ${demean_flag}; then
    echo "prepare step failed" >&2
    exit 1
fi


##############################
###  2. RESAMPLE TO 32k    ###
##############################

module load workbench

[[ -f "${to_sphere_L}" ]] || { echo "missing subject sphere ${to_sphere_L}" >&2; exit 1; }

# every ico-6 map written by prepare: control, lucas, samuel (+ raw when demeaned)
for in_metric in "${out_dir}"/*_ico6-"${subject}".L.shape.gii; do
    out_metric="${in_metric%.L.shape.gii}_32k_fs_LR.L.shape.gii"
    echo "Resampling $(basename "${in_metric}")"

    # all maps get exactly the same treatment
    wb_command -set-structure "${in_metric}" CORTEX_LEFT || exit 1
    wb_command -metric-resample "${in_metric}" "${from_sphere_L}" "${to_sphere_L}" BARYCENTRIC "${out_metric}" || exit 1
done

# surfaces for viewing the 32k files in wb_view
mkdir -p "${out_dir}/surfaces"
for surf in sphere midthickness inflated; do
    cp "${native_dir}/${subject}.L.${surf}.32k_fs_LR.surf.gii" "${out_dir}/surfaces/" 2>/dev/null \
        || echo "note: ${subject}.L.${surf}.32k_fs_LR.surf.gii not found" >&2
done


##############################
###  3. COMPARE            ###
##############################

python3 ./single_subject_downsample.py compare --config "${param_path}" --out_dir "${out_dir}" \
    --subject "${subject}" || exit 1

echo "Done: ${out_dir}"
