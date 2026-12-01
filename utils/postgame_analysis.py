'''
Postgame analysis for one run of tools/recon_pipeline.py.

Run after run_recon_pipeline.sh has resampled the snapshot reconstructions back to each
subject's 32k_fs_LR sphere. Takes the run's results folder (recon_pipeline.py --out_dir)
and computes two sets of metrics:

1. Brain space (32k_fs_LR), for the high / median / low snapshot subjects:
   Pearson r and MAE between the resampled original and the reconstruction.

2. Per-vertex z-scoring (model space, EVERY test subject, from <recon_dir>/bulk_data):
   each vertex is z-scored against the test-set distribution of the ORIGINAL data at
   that vertex, z = (x - mu_v) / sd_v, using the same mu_v / sd_v for originals and
   reconstructions. Errors are then in units of between-subject SD, so a vertex where
   everyone looks alike cannot hide a reconstruction that misses the individual.
     z_mae                  mean |z_recon - z_orig|
     z_corr                 per-subject r between z_orig and z_recon (individual-
                            differences correlation, with every vertex weighted equally)
     frac_abs_zerr_gt_1/_2  fraction of vertices where the reconstruction is off by
                            more than 1 / 2 between-subject SDs
     vertex_r               per-vertex r ACROSS subjects between original and recon:
                            does the reconstruction track who is high/low at that vertex?
   Vertices with ~zero between-subject SD are excluded (counted in n_vertices_constant).

Outputs go to <recon_dir>/postgame/:
   snapshot_metrics.csv        one row per snapshot subject (brain-space + z metrics)
   zscore_per_subject.csv      z metrics for every test subject
   vertex_*.npy                per-vertex maps, same layout as bulk_data/targets_data.npy
                               minus the subject axis (NaN at excluded vertices)

The summary is added as `postgame.*` columns to this run's existing row in the
experiment log (matched on out_dir), so hparams are not written twice.

Usage:
    python3 postgame_analysis.py --recon_dir <recon_pipeline out_dir> --config <hparams yml>
'''

import argparse
import os
import re
import sys
import time
from datetime import datetime

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import stats

# experiment_log.py sits next to this file; make the import work from any working directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from experiment_log import update_experiment, raise_on_sigterm, status_from_exception


LEVELS = ('high', 'median', 'low')

# resampled snapshot names, as written by run_recon_pipeline.sh step 2, e.g.
#   original_high_corr_subj_100307_corrThickness_32k_fs.L.shape.gii
# (the '_corr_' / '_correlation_' part is not fixed, so it is matched loosely)
ORIGINAL_RE = re.compile(
    r'^original_(?P<level>high|median|low)_.*subj_(?P<subject>\d+)_.*_32k_fs\.L\.shape\.gii$')

SD_EPS = 1e-8


##############################
######    BRAIN SPACE    #####
##############################

def load_metric(path):
    '''Load a .shape.gii as a flat float array (handles 1 or several channels).'''
    arr = np.asarray(nib.load(path).agg_data(), dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] > arr.shape[1]:
        arr = arr.T  # (V, C) -> (C, V), so channels are flattened in a consistent order
    return arr.ravel()


def brain_space_metrics(recon_dir):
    '''r and MAE for every resampled original/reconstructed snapshot pair in recon_dir.'''
    rows, missing = [], []
    for name in sorted(os.listdir(recon_dir)):
        m = ORIGINAL_RE.match(name)
        if m is None:
            continue
        recon_name = 'reconstructed_' + name[len('original_'):]
        recon_path = os.path.join(recon_dir, recon_name)
        if not os.path.isfile(recon_path):
            print(f'WARNING: no reconstruction for {name} (expected {recon_name})')
            missing.append(name)
            continue

        orig = load_metric(os.path.join(recon_dir, name))
        recon = load_metric(recon_path)
        if orig.shape != recon.shape:
            raise ValueError(f'{name}: original {orig.shape} and reconstruction '
                             f'{recon.shape} have different sizes')

        ok = np.isfinite(orig) & np.isfinite(recon)
        rows.append({
            'level': m.group('level'),
            'subject': int(m.group('subject')),
            'brain_r': float(stats.pearsonr(orig[ok], recon[ok]).statistic),
            'brain_mae': float(np.mean(np.abs(orig[ok] - recon[ok]))),
            'brain_n_vertices': int(ok.sum()),
            'original_file': name,
            'reconstructed_file': recon_name,
        })
        print(f"[brain] {m.group('level'):>6} subj {m.group('subject')}: "
              f"r = {rows[-1]['brain_r']:.4f}, MAE = {rows[-1]['brain_mae']:.4f}")
    return rows, missing


##############################
###  PER-VERTEX Z-SCORING  ###
##############################

def zscore_metrics(recon_dir, out_folder):
    '''Per-vertex z-scoring over all test subjects in <recon_dir>/bulk_data.'''
    bulk = os.path.join(recon_dir, 'bulk_data')
    targets = np.load(os.path.join(bulk, 'targets_data.npy'))
    preds = np.load(os.path.join(bulk, 'predicted_data.npy'))
    subjects = np.load(os.path.join(bulk, 'subjects_data.npy'))

    n = targets.shape[0]
    vertex_shape = targets.shape[1:]
    if preds.shape != targets.shape:
        raise ValueError(f'targets {targets.shape} and predictions {preds.shape} differ')
    if n < 3:
        raise ValueError(f'per-vertex z-scoring needs at least 3 test subjects, got {n}')

    t = targets.reshape(n, -1).astype(np.float64)
    p = preds.reshape(n, -1).astype(np.float64)
    subject_ids = subjects.reshape(n, -1)[:, 0].astype(np.int64)

    # per-vertex reference distribution: the test set's ORIGINAL data
    mu = t.mean(axis=0)
    sd = t.std(axis=0, ddof=1)
    valid = np.isfinite(sd) & (sd > SD_EPS)

    zt = (t[:, valid] - mu[valid]) / sd[valid]
    zp = (p[:, valid] - mu[valid]) / sd[valid]
    abs_zerr = np.abs(zp - zt)

    per_subject = pd.DataFrame({
        'subject': subject_ids,
        'z_mae': abs_zerr.mean(axis=1),
        'z_corr': stats.pearsonr(zt, zp, axis=1).statistic,
        'frac_abs_zerr_gt_1': (abs_zerr > 1).mean(axis=1),
        'frac_abs_zerr_gt_2': (abs_zerr > 2).mean(axis=1),
    })
    per_subject.to_csv(os.path.join(out_folder, 'zscore_per_subject.csv'), index=False)

    # per-vertex r across subjects (original vs reconstruction)
    tc = t[:, valid] - t[:, valid].mean(axis=0)
    pc = p[:, valid] - p[:, valid].mean(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        vertex_r = (tc * pc).sum(axis=0) / np.sqrt((tc ** 2).sum(axis=0) * (pc ** 2).sum(axis=0))

    def full_map(values):
        out = np.full(t.shape[1], np.nan)
        out[valid] = values
        return out.reshape(vertex_shape)

    np.save(os.path.join(out_folder, 'vertex_mean.npy'), mu.reshape(vertex_shape))
    np.save(os.path.join(out_folder, 'vertex_sd.npy'), sd.reshape(vertex_shape))
    np.save(os.path.join(out_folder, 'vertex_mean_abs_zerr.npy'), full_map(abs_zerr.mean(axis=0)))
    np.save(os.path.join(out_folder, 'vertex_r.npy'), full_map(vertex_r))

    summary = {
        'n_subjects': int(n),
        'n_vertices_used': int(valid.sum()),
        'n_vertices_constant': int((~valid).sum()),
        'z_mae': float(np.nanmean(per_subject['z_mae'])),
        'z_corr_mean': float(np.nanmean(per_subject['z_corr'])),
        'z_corr_median': float(np.nanmedian(per_subject['z_corr'])),
        'frac_abs_zerr_gt_1': float(np.nanmean(per_subject['frac_abs_zerr_gt_1'])),
        'frac_abs_zerr_gt_2': float(np.nanmean(per_subject['frac_abs_zerr_gt_2'])),
        'vertex_r_mean': float(np.nanmean(vertex_r)),
        'vertex_r_median': float(np.nanmedian(vertex_r)),
    }
    print('[zscore] ' + ' | '.join(
        f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in summary.items()))
    return summary, per_subject


##############################
###  MAIN                   ###
##############################

def main(recon_dir, record):
    '''Fills `record` as it goes, so partial results are logged if a later step fails.'''
    out_folder = os.path.join(recon_dir, 'postgame')
    os.makedirs(out_folder, exist_ok=True)
    record['out_folder'] = out_folder

    z_summary, per_subject = zscore_metrics(recon_dir, out_folder)
    record['zscore'] = z_summary

    brain_rows, missing = brain_space_metrics(recon_dir)
    record['n_brain_pairs'] = len(brain_rows)

    # snapshot subjects: brain-space metrics + their own z metrics
    z_by_subject = per_subject.drop_duplicates('subject').set_index('subject')
    for row in brain_rows:
        if row['subject'] in z_by_subject.index:
            for col in ('z_mae', 'z_corr', 'frac_abs_zerr_gt_1', 'frac_abs_zerr_gt_2'):
                row[col] = float(z_by_subject.loc[row['subject'], col])
        record[row['level']] = {k: row.get(k) for k in
                                ('subject', 'brain_r', 'brain_mae', 'z_mae', 'z_corr')}

    if brain_rows:
        order = {lvl: i for i, lvl in enumerate(LEVELS)}
        snapshot = pd.DataFrame(brain_rows).sort_values('level', key=lambda c: c.map(order))
        snapshot.to_csv(os.path.join(out_folder, 'snapshot_metrics.csv'), index=False)

    # fail loudly (after logging the z metrics) if the resampled snapshots are incomplete
    found = {row['level'] for row in brain_rows}
    absent = [lvl for lvl in LEVELS if lvl not in found]
    if absent or missing:
        raise FileNotFoundError(
            f'resampled snapshot pairs missing for levels {absent or "-"}; '
            f'originals without a reconstruction: {missing or "-"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Brain-space and per-vertex z-scored metrics for one recon_pipeline.py run')
    parser.add_argument('--recon_dir', type=str, required=True,
                        help='the run\'s results folder (recon_pipeline.py --out_dir)')
    parser.add_argument('--config', type=str, default=None,
                        help='hparams yml used for the run; only logging.experiment_log is read '
                             '(default: experiment_log.csv at the repo root)')
    args = parser.parse_args()

    recon_dir = os.path.abspath(args.recon_dir)
    log_path = None
    if args.config:
        with open(args.config) as f:
            log_path = (yaml.safe_load(f).get('logging', {}) or {}).get('experiment_log')

    record = {'status': 'running', 'timestamp': datetime.now().isoformat(timespec='seconds')}
    raise_on_sigterm()
    start = time.time()
    try:
        main(recon_dir, record)
        record['status'] = 'completed'
    except BaseException as e:
        record['status'] = status_from_exception(e)
        record['error'] = f'{type(e).__name__}: {e}'
        raise
    finally:
        record['duration_s'] = round(time.time() - start, 1)
        # recon_pipeline.py logs out_dir as an absolute path; attach to that row
        update_experiment({'out_dir': recon_dir}, {'postgame': record}, log_path)
