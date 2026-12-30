# SiT Structural Encoder — sMRI Surface Autoencoder

This repo is the **structural MRI (sMRI) branch** of a lab project on depression. The project's goal is to translate between modalities: each modality (tabular behavioural data, sMRI, …) gets its own encoder that produces a latent space, and the latent spaces are then fused so one modality can be translated into another.

This repo builds a **transformer autoencoder for reconstruction** using cortical surface data from HCP Young Adult (HCP-YA). The encoder is a Surface Vision Transformer (SiT), forked from [metrics-lab/surface-vision-transformers](https://github.com/metrics-lab/surface-vision-transformers), with a transformer decoder added. Left-hemisphere surfaces on an ico-6 sphere (40,962 vertices) are split into 320 ico-2 patches, compressed to a single latent vector, and reconstructed from it.

> Status: work in progress. See `weekly_log.md` for the development history.

---

## Repository structure

Folders and files named `LEGACY` / `-LEGACY` are left out. They hold code from the original SiT/MS-SiT fork that isn't part of the active pipeline.

```
SiT_structural_encoder/
├── run_recon_pipeline.sh                 # SLURM: end-to-end job (train + test + export → resample → [postgame])
├── config/
│   └── hparams_recon.yml                 # Hyperparameters and paths (model, optimiser, scheduler, logging)
├── models/
│   └── sit_recon_encoder.py              # SiT encoder + transformer decoder (autoencoder)
├── tools/
│   ├── recon_pipeline.py                 # Train, validate, test, and export snapshot reconstructions
│   └── model_train_recon.py              # Older training-only script, superseded by recon_pipeline.py
├── utils/
│   ├── utils.py                          # Dataloaders, correlation, GIFTI export, native-space resampling, scatter plots
│   ├── experiment_log.py                 # Experiment log CSV: one row per run (see "Experiment log")
│   ├── postgame_analysis.py              # Post-hoc metrics on a finished run (brain space + per-vertex z-scoring)
│   ├── postgame_analysis_copy.py         # Work-in-progress version: brain-space metrics only (run by postgame.sh)
│   ├── postgame.sh                       # SLURM: runs postgame_analysis_copy.py on one existing run folder
│   ├── brain_ico_downsample_and_save_raw.ipynb  # Builds patched train/val/test .npy arrays from ico-6 GIFTIs
│   └── testing/                          # Retired scripts and scratch notebooks (see below)
├── patch_extraction/
│   └── triangle_indices_ico_6_sub_ico_{1..5}.csv  # ico-6 vertex indices per sub-ico patch
├── surfaces/
│   ├── ico-{0..6}.L.surf.gii, ico-6.R.surf.gii    # Template icospheres
│   ├── img_indices_40962.npy, img_weights_40962.npy
│   └── metric_resample.py, metric_resample_labels.py  # Upstream resampling helpers (not used by the active pipeline)
├── experiment_log.csv                    # Created on first run (path set by logging.experiment_log)
├── requirements.txt
├── weekly_log.md                         # Development log
├── README-LEGACY.md                      # Original upstream SiT README
└── README.md
```

`utils/testing/` holds the scripts that `run_recon_pipeline.sh` replaced (`launchpad.sh`, `reinflate_recon.sh`, `recon_save_as_gifti.py`), the demeaning inspection tools (`demean_pipeline.py`, `demeaning_snapshot.sh`), and the scratch notebooks `recon-TESTING.ipynb` and `demean-TESTING.ipynb`.

---

## Setup & dependencies

`requirements.txt` lists:

```
pyyaml
timm
pandas
einops
vit-pytorch
nibabel
tensorboard
```

```bash
pip install -r requirements.txt
```

The active code also imports these packages, which are **not** in `requirements.txt`:

| Package | Used in |
| --- | --- |
| `torch` | everywhere |
| `numpy` | everywhere |
| `scipy` | `utils/utils.py`, `tools/recon_pipeline.py`, `utils/postgame_analysis.py` |
| `matplotlib`, `seaborn` | `utils/utils.py` |
| `scikit-learn` | `brain_ico_downsample_and_save_raw.ipynb` (`train_test_split`) |

TODO: pin versions and add the missing packages to `requirements.txt`. TODO: state the Python version (the `__pycache__` files suggest CPython 3.12).

**External tools:**
- [Connectome Workbench](https://www.humanconnectome.org/software/connectome-workbench) (`wb_command`). `run_recon_pipeline.sh` loads it with `module load workbench`; `utils.py` calls it through `subprocess` for `resample_type: samuel`.
- The `.sh` scripts are SLURM batch scripts written for the WashU CHPC cluster (`--partition=tier2_cpu`, `--account=janine_bijsterbosch`).

**Hard-coded paths:** most scripts point at absolute CHPC paths under `/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/...`. Running anywhere else means editing them (see [Known limitations](#known-limitations)).

---

## Data requirements

- **Source:** HCP-YA (S1200), both hemispheres. Each hemisphere is its own row in the arrays (label 0 = L, 1 = R), and is demeaned and medial-wall-masked with its own hemisphere's training mean map and mask.
- **Input to preprocessing** (under `data.path_to_workdir` = `.../lucas_scratch/HCP_YA`):
  - `resampled_icos/<subject_id>/<subject_id>_ico6.L.shape.gii`: per-subject metric already resampled to ico-6 (40,962 vertices). TODO: document which script produced these and which metric they hold (the pipeline labels its outputs `corrThickness`).
  - `unrestricted_hcp_freesurfer.csv`: the first two columns are used as `[subject_id, sex]`.
  - `HCP_YA_subjects_2026_10_22_12_06_42.csv`: restricted HCP data; columns `[0, 5, 6, 7]` are read as `[subject_id, family_id, mother_id, father_id]`.
- **For resampling to brain space:** native HCP spheres at `/ceph/chpc/rcif_datasets/hcpya/S1200/<id>/MNINonLinear/fsaverage_LR32k/<id>.L.sphere.32k_fs_LR.surf.gii`.

HCP restricted data has access rules. Don't commit any data files (`data/*` is already in `.gitignore`).

---

## Quick start

1. Build the patched arrays once (see [Preprocessing](#preprocessing)).
2. Check `config/hparams_recon.yml` (see [Configuration](#configuration)).
3. If needed, edit the variables at the top of `run_recon_pipeline.sh`:

   | Variable | Meaning |
   | --- | --- |
   | `repo_dir` | Repo location on the cluster |
   | `param_path` | Config file (default `${repo_dir}/config/hparams_recon.yml`) |
   | `recons_root` | Parent folder for results; each job writes to `${recons_root}/<YYYY-MM-DD-HHMMSS>_job<SLURM_JOB_ID>` |
   | `base_dir` | HCP S1200 root (native 32k spheres) |
   | `icos_dir` | Template icospheres (`${repo_dir}/surfaces`) |

4. Submit it. Paths are absolute, so it works from any directory:

   ```bash
   sbatch run_recon_pipeline.sh
   ```

   SLURM request: 8 CPUs, 12G per CPU, 8 h limit. Logs go to `.../logs/batch/recon_pipeline_<jobid>.out/.err`.

5. Run postgame analysis on the finished run folder. This step is commented out in `run_recon_pipeline.sh` for now, so run it separately: set `recon_dir` in `utils/postgame.sh` to the run folder, then `sbatch utils/postgame.sh`. [TODO: confirm whether step 3 will be re-enabled in `run_recon_pipeline.sh`, and with which postgame script.]

---

## Pipeline steps

| Step | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 0. Preprocess (once) | `utils/brain_ico_downsample_and_save_raw.ipynb` | Per-subject ico-6 GIFTIs, HCP CSVs, `triangle_indices_ico_6_sub_ico_2.csv` | `{train,validation,test}_L_{data,labels,subjects}.npy` in `data.path_to_workdir` |
| 1. Train + test + export | `tools/recon_pipeline.py --config <yml> --out_dir <dir>` | Config, patched `.npy` arrays | Model run folder (checkpoints, `hparams.yml`, TensorBoard); in `out_dir`: `bulk_data/`, `recons_snapshot/`, snapshot `.shape.gii` files; one experiment-log row |
| 2. Resample to 32k | `wb_command` loop in `run_recon_pipeline.sh` | ico-6 snapshot GIFTIs in `out_dir`, `surfaces/ico-6.L.surf.gii`, native 32k spheres | `<id>_<snapshot name>_corrThickness_32k_fs.L.shape.gii`; ico-6 originals moved to `original_icos/`; subject surfaces copied to `surfaces/` |
| 3. Postgame | `utils/postgame_analysis.py --recon_dir <out_dir> --config <yml>` (currently run as `postgame_analysis_copy.py` via `utils/postgame.sh`) | `out_dir` from steps 1–2 | `postgame.*` columns on the run's experiment-log row; `out_dir/postgame/` files (full version only) |

`tools/recon_pipeline.py` merges the old `tools/model_train_recon.py` (training) and `utils/recon_save_as_gifti.py` (testing and export), so the test set is run once and everything is logged to one row.

### Snapshot export modes (`testing.resample_type`)

After testing, step 1 picks the highest-, median- and lowest-correlation test subjects and saves their original and reconstructed data as GIFTIs, in one of two ways:

| `resample_type` | Function (`utils/utils.py`) | What it writes |
| --- | --- | --- |
| `lucas` | `save_reconstruction_lucas` | ico-6 `original_<level>_corr-<id>-.L.shape.gii` and `reconstructed_<level>_corr-<id>-.L.shape.gii`, which step 2 then resamples to 32k |
| `samuel` (current config) | `save_reconstruction_samuel` → `ico_matrix_to_native_mesh` | Resamples straight to the subject's native 32k sphere with `wb_command`, writing `original_<level>_corr-<id>-.L.shape.gii`, `recon_<level>_corr-<id>-.L.shape.gii` and a `.dscalar.nii` |

[TODO: confirm which mode is final. With `samuel`, the outputs are already in 32k space, so step 2 should not resample them again.]

### Preprocessing

Open and run `utils/brain_ico_downsample_and_save_raw.ipynb` from top to bottom. Edit `data_path` and `patch_extraction_path` in cell 3 if needed. The notebook:

1. Lists the numeric subject folders in `resampled_icos/`.
2. Splits **by family**: 70% train, then the remainder split evenly into test and validation (`preprocess_and_sort(scans_ids, family_data, 0.7, 0.15)`), so siblings and twins never cross splits. `train_test_split` isn't seeded, so the split changes on every run.
3. Patches each subject's ico-6 data onto the ico-2 grid (320 patches × 153 vertices) using `patch_extraction/triangle_indices_ico_6_sub_ico_2.csv`.
4. Saves the following to `data_path`:
   - `{train,validation,test}_L_data.npy`: shape `[N, 1, 320, 153]`
   - `{train,validation,test}_L_labels.npy`: hemisphere (0 = L, 1 = R), shape `[N, 1]`; used to name and resample the exported snapshots
   - `{train,validation,test}_L_subjects.npy`: HCP subject IDs, shape `[N, 1]`

The saved output shows 1113 subjects → train 772 / test 167 / validation 174.

---

## Output folder layout

**Model run folder**, in `logging.folder_to_save_model`:

```
<YYYY-MM-DD-HH:MM:SS>-epoch_<E>-LR_<LR>-dims_<dim>-optim_<opt>/
├── best_model.pth       # weights with the lowest validation MAE (plain state_dict)
├── model_final.pth      # last-epoch weights
├── hparams.yml          # config + results block (best_mae, best_corr, best_epoch, test_accuracy [= test MAE], test_correlation, ...)
└── events.out.tfevents.*  # TensorBoard
```

**Results folder** (`out_dir` = `${recons_root}/<date-time>_job<SLURM_JOB_ID>`) after a full run with `resample_type: lucas`:

```
<date-time>_job<id>/
├── bulk_data/
│   ├── targets_data.npy           # all test subjects, [N, 1, 320, 153]
│   ├── predicted_data.npy         # reconstructions, same shape
│   ├── subjects_data.npy          # HCP subject IDs
│   └── subject_correlations.csv   # per-subject r (index into the arrays above)
├── recons_snapshot/
│   ├── {high,median,low}_{target,recon,delta}_subj-<id>-.npy
│   └── {high,median,low}_corr-<id>-          # scatter plot (predicted vs ground truth)
├── <id>_original_<level>_corr_corrThickness_32k_fs.L.shape.gii       # step 2 output
├── <id>_reconstructed_<level>_corr_corrThickness_32k_fs.L.shape.gii  # step 2 output
├── original_icos/                 # the ico-6 GIFTIs step 2 resampled
├── surfaces/                      # each snapshot subject's 32k sphere, midthickness and inflated surfaces
└── postgame/                      # postgame_analysis.py only (see below)
```

`postgame/` (written by `postgame_analysis.py`; `postgame_analysis_copy.py` currently writes no files, only the log columns):

| File | Contents |
| --- | --- |
| `snapshot_metrics.csv` | One row per snapshot subject: brain-space and z metrics |
| `zscore_per_subject.csv` | z metrics for every test subject |
| `vertex_mean.npy`, `vertex_sd.npy` | Per-vertex mean and SD of the test-set originals |

---

## Experiment log

`utils/experiment_log.py` keeps one CSV (`experiment_log.csv`; set the path with `logging.experiment_log`). An old `.json`/`.jsonl` path in a config is switched to `.csv` automatically.

- **One row per run** of `recon_pipeline.py`, written when the run ends, **including failed or timed-out runs**. `status` is `completed`, `failed` or `interrupted` (SLURM time limit or `scancel`).
- **Nested fields become dotted columns:** `hparams.LR`, `metrics.test_mae`, `postgame.high.brain_mae`, …
- **New columns are added automatically**; older rows get empty cells.
- **Postgame updates the same row:** it matches on `out_dir` and adds `postgame.*` columns, so hyperparameters are written once per run. A rerun replaces the old `postgame.*` values. If no row matches, a new row is appended.
- Writes are file-locked, so concurrent SLURM jobs don't corrupt the file.

| Columns | Contents |
| --- | --- |
| `timestamp`, `slurm_job_id`, `host` | When and where the run ended |
| `status`, `error`, `duration_s` | Outcome; `error` holds the exception for failed runs |
| `config_file`, `out_dir`, `run_dir` | Config used, results folder, model run folder |
| `hparams.*` | Key hyperparameters (full config is in the run's `hparams.yml`) |
| `metrics.*` | Training/validation/test metrics (see glossary) |
| `postgame.*` | `status`, `error`, `timestamp`, `duration_s`, `n_brain_pairs`, and per level `postgame.<level>.{subject, brain_corr, brain_mae}` |

```python
import pandas as pd
log = pd.read_csv('experiment_log.csv')
done = log[log['status'] == 'completed']
done[['out_dir', 'hparams.LR', 'metrics.best_val_mae', 'metrics.test_corr_individual']]
```

---

## Metrics glossary

"r" is the per-subject Pearson correlation between original and reconstruction across vertices. "Individual" metrics subtract the training-set vertex-wise mean from both first, so a model that only outputs the group average scores about 0.

| Metric | What it measures / how to read it |
| --- | --- |
| `metrics.baseline_val_mae` | Val MAE if every subject is predicted as the train group mean. The model must beat this to be learning individual structure. |
| `metrics.n_train`, `n_val`, `n_test`, `n_params` | Split sizes and trainable parameter count |
| `metrics.epochs_completed` | Epochs finished (lower than `hparams.epochs` if the run was cut short) |
| `metrics.final_train_{loss,mae,corr,corr_individual}` | Last-epoch training values |
| `metrics.final_grad_norm`, `final_lr` | Last-epoch mean pre-clip gradient norm and learning rate |
| `metrics.final_val_{loss,mae,corr,corr_individual}` | Last validation values |
| `metrics.best_epoch`, `best_val_{mae,corr,corr_individual}` | The epoch selected as `best_model.pth` (lowest val MAE) |
| `metrics.test_mae` | Test MAE of the best model (lower is better) |
| `metrics.test_corr_{mean,median,min,max}` | Distribution of per-subject test r |
| `metrics.test_corr_individual` | Mean individual r on the test set. The key metric: does the reconstruction capture what makes each subject different? |
| `metrics.{high,median,low}_subject`, `_corr` | The snapshot subjects and their test r |
| `postgame.<level>.brain_corr` | r between original and reconstruction after resampling to the subject's 32k brain surface |
| `postgame.<level>.brain_mae` | MAE on the 32k brain surface |

`postgame_analysis.py` also z-scores every vertex against the test set's original data (z = (x − mean_v) / sd_v, applied with the same mean/sd to the reconstructions), so errors are in units of between-subject SD. It reports `z_mae`, `z_corr`, the fraction of vertices with |z error| > 1 and > 2, and `vertex_r` (r across subjects at each vertex). [TODO: confirm whether per-vertex z-scoring stays in the postgame step; `postgame_analysis_copy.py` leaves it out.]

---

## Configuration

`config/hparams_recon.yml`, keys used by the active pipeline:

| Section | Keys | Notes |
| --- | --- | --- |
| `data` | `path_to_workdir` | Folder holding the patched `*_L_*.npy` arrays |
| `logging` | `folder_to_save_model` | Parent folder for model run folders |
| | `folder_to_save_recons` | [TODO: confirm use; `run_recon_pipeline.sh` sets the results folder through `recons_root` instead] |
| | `experiment_log` | Path to `experiment_log.csv` |
| `training` | `LR`, `bs`, `bs_val` (always 1), `epochs`, `val_epoch`, `loss` (`mse`/`l1`), `seed`, `grad_clip` (null disables), `gpu` | |
| | `init_weights`, `weights_source` | `init_weights: recon` loads `best_model.pth` from `weights_source`; otherwise trains from scratch |
| `testing` | `resample_type` | `lucas` or `samuel` (see [Snapshot export modes](#snapshot-export-modes-testingresample_type)) |
| `transformer` | `dim`, `depth`, `dec_depth`, `heads`, `mlp_dim`, `latent_dim`, `pool` (`cls`/`mean`), `num_channels`, `dim_head`, `dropout`, `emb_dropout`, `model` (`SiT`) | |
| `optimisation` / `Adam` / `AdamW` / `SGD` | `optimiser`, `weight_decay` (+ `momentum`, `nesterov` for SGD) | |
| `scheduler` | `name` (`warmup_cosine`/`none`), `warmup_epochs`, `min_lr` | Stepped per batch. Write `min_lr` as `1.0e-6`, not `1e-6` (PyYAML reads `1e-6` as a string) |
| `mesh_resolution`, `sub_ico_<n>` | `ico_res`, `ico_down_res`; `num_patches`, `num_vertices` | Defaults: ico-6 mesh, ico-2 grid (320 × 153) |

---

## Model

`models/sit_recon_encoder.py` defines `SiT`, a ViT-style surface autoencoder:

- **Encoder (`encode`):** `[B, C, N, V]` → patch linear embedding → prepend CLS token + learned positional embedding → `vit_pytorch.vit.Transformer` (`depth`) → CLS token (or mean, with `pool='mean'`) → `LayerNorm` + `Linear` → latent `[B, latent_dim]`.
- **Decoder (`decode`):** latent → `Linear` to `dim` → concatenated after `num_patches` learned query tokens + decoder positional embedding → `Transformer` (`dec_depth`) → drop the latent token → `Linear` to `patch_dim` → reshape to `[B, 1, N, V]`.
- **`forward(x)`:** `decode(encode(x))`.
- With the default config (`dim 192`, `depth 12`, `dec_depth 4`, `heads 6`, `latent_dim 768`, ico-2 grid), the input is `[B, 1, 320, 153]` and the latent is 768-d.

Training uses reconstruction loss (target = input). The best model is the one with the **lowest validation MAE**, checked every `val_epoch` epochs and on the last epoch. TensorBoard logs `loss/`, `mae/`, `corr/`, `corr_individual/` × `train`/`val`, plus `lr` and `grad_norm/train`.

---

## Results so far

From `weekly_log.md` only. These haven't been re-verified in this README.

- Without demeaning: about 0.92 per-subject correlation between reconstruction and target. Further inspection (`utils/testing/recon-TESTING.ipynb`) suggested the model **had learned the group mean** (near-identical reconstructions across subjects). `test_corr_individual` now tracks this directly.
- With per-vertex demeaning and per-subject normalization: training **did not converge** (correlation about 0.0).

TODO: record the current best run (run folder, config, val/test MAE and correlation); `experiment_log.csv` now holds these.

---

## Known limitations

- **1 channel only.** The `samuel` export mode and `utils/testing/single_subject*` still handle the left hemisphere only.
- **Hard-coded cluster paths** remain in `utils.save_reconstruction_lucas`, `utils.ico_matrix_to_native_mesh`, the `.sh` scripts and the notebook.
- **The non-seeded split** in the notebook means the train/val/test arrays can't be reproduced exactly.
- `get_dataloaders` uses `num_workers=16`, but `run_recon_pipeline.sh` requests only 8 CPUs, on a CPU partition (`tier2_cpu`) with no GPU.
- The model's decoder always reshapes its output to 1 channel, whatever `num_channels` is.
- The `postgame.*` columns of an older run may use `brain_r` instead of `brain_corr`, depending on which postgame script wrote them.

---

## Credits

Built on the Surface Vision Transformer (Dahan et al., MIDL 2022) from [metrics-lab/surface-vision-transformers](https://github.com/metrics-lab/surface-vision-transformers), which uses [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch). Citation details are in `README-LEGACY.md`.
