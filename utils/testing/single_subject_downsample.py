'''
Resampling round-trip test for ONE subject, with no model in the loop.

    ico-6 metric (resampled_icos)  --patch-->  [C, 320, 153] (ico-2 patch space)
                                   --unpatch (lucas | samuel)-->  ico-6 .shape.gii
    (single_subject.sh then resamples every ico-6 file to the subject's 32k_fs_LR sphere)

The unpatch step uses the SAME functions the pipeline uses at test time
(utils.save_reconstruction_lucas / save_reconstruction_samuel), with the patched data passed
as both "input" and "reconstruction". Any difference between the modes, or between a mode
and the untouched input, therefore comes from resampling, not from the model.

Two sub-commands:
    prepare  - patch, unpatch with each mode, check the ico-6 round trip, write ico-6 files
    compare  - after wb_command, compare the 32k files with each other

Outputs in --out_dir:
    control_ico6-<subj>.L.shape.gii      untouched input (copied), the reference
    lucas_ico6-<subj>.L.shape.gii        round trip through patch space, lucas export
    samuel_ico6-<subj>.L.shape.gii       round trip through patch space, samuel export
    subj_<subj>_patches.npy              the [C, 320, 153] patch-space array
    roundtrip_ico6.csv                   ico-6 check (prepare)
    roundtrip_32k.csv                    brain-space check (compare)
'''

import argparse
import csv
import os
import shutil
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

# this file lives in utils/. When run as a script, Python puts utils/ on sys.path, and
# utils/utils.py would then shadow the `utils` folder (a namespace package). Drop that entry
# and put the repo root first so `utils.utils` resolves the same way as in recon_pipeline.py.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path = [REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or os.curdir) != HERE]
from utils.utils import save_reconstruction_lucas, save_reconstruction_samuel  # noqa: E402

MODES = ('lucas', 'samuel')
DEFAULT_DATA_PATH = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/HCP_YA"



def demean(x, subject_norm=True, eps=1e-8):
    '''
    Per-subject z-score over cortex, then subtract the train vertex-wise mean map.

    The medial wall (no cortex, stored as 0 in HCP data) is excluded: it is found as the
    positions that are exactly 0 in EVERY training subject, left out of each subject's mean
    and SD, and set back to 0 in the output. Including it would make each subject's SD track
    their mean thickness and would leave subject-specific, non-anatomical values on the wall.
    The same (train-derived) mask is applied to val and test.
    '''
    # [B, C, N, V] --> [1, C, N, V], True on the medial wall
    medial_wall = (x == 0).all(axis=0, keepdims=True)
    cortex = ~medial_wall
    n_cortex = int(cortex.sum())   # python int, so float32 input stays float32
    print(f"medial wall: {medial_wall.mean():.2%} of positions excluded from normalisation")

    def subject_normalize(y):
        ## z-score each subject over its cortical positions only
        # [B, C, N, V] --> [B, 1, 1, 1]

        ## always the train mean

        mean = (y * cortex).sum(axis=(1,2,3), keepdims=True) / n_cortex
        std = np.sqrt((((y - mean) * cortex) ** 2).sum(axis=(1,2,3), keepdims=True) / n_cortex)
        return np.where(cortex, (y - mean) / (std + eps), 0)

    # per-subject normalization
    if subject_norm == True:
        x = subject_normalize(x)

    ## take the average of each vertex across subjects (work with inter-subject vertices)
    # [B, C, N, V] --> [1, C, N, V]  (0 on the medial wall, since every subject is 0 there)
    vertexwise_mean_map = x.mean(axis = 0, keepdims=True)
    #vertexwise_std_map = train.std(axis = 0, keepdims=True)
    print(f"vertex mean map dims: {vertexwise_mean_map.shape}")

    # demeaning here; keep the medial wall at exactly 0
    x_demeaned = np.where(cortex, x - vertexwise_mean_map, 0)
    return x_demeaned


def load_metric(path):
    '''GIFTI metric -> [n_vertices, n_channels] float64.'''
    arrays = [np.asarray(d.data, dtype=np.float64).reshape(-1) for d in nib.load(path).darrays]
    return np.stack(arrays, axis=1)


def patch_indices(config):
    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    path = os.path.join(REPO_ROOT, 'patch_extraction',
                        f'triangle_indices_ico_{ico_res}_sub_ico_{ico_down_res}.csv')
    return pd.read_csv(path)


def to_patches(ico6, config):
    '''[40962, C] -> [C, num_patches, num_vertices], the same patching as the training data.'''
    ico_down_res = config['mesh_resolution']['ico_down_res']
    num_patches = config[f'sub_ico_{ico_down_res}']['num_patches']
    num_vertices = config[f'sub_ico_{ico_down_res}']['num_vertices']
    num_channels = config['transformer']['num_channels']
    if ico6.shape[1] != num_channels:
        raise ValueError(f'input has {ico6.shape[1]} channels, config expects {num_channels}')

    idx = patch_indices(config)
    patches = np.zeros((num_channels, num_patches, num_vertices), dtype=np.float32)
    for j in range(num_patches):
        patches[:, j, :] = ico6[idx[str(j)].to_numpy()].T
    return patches


def stats(ref, other):
    '''r, max |diff| and MAE between two maps, over vertices where both are finite.'''
    a, b = np.asarray(ref).reshape(-1), np.asarray(other).reshape(-1)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')
    d = np.abs(a - b)
    return {'n_vertices': int(ok.sum()), 'r': r, 'max_abs_diff': float(d.max()), 'mae': float(d.mean())}


def write_rows(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {path}')
    for row in rows:
        print('  ' + ' | '.join(f'{k}={v:.6g}' if isinstance(v, float) else f'{k}={v}'
                                for k, v in row.items()))


def prepare(args, config):
    os.makedirs(args.out_dir, exist_ok=True)
    ico_res = config['mesh_resolution']['ico_res']
    subj = args.subject

    src = os.path.join(args.data_path, 'resampled_icos', subj, f'{subj}_ico{ico_res}.L.shape.gii')
    ico6 = load_metric(src)
    print(f'loaded {src}: {ico6.shape}')

    control = os.path.join(args.out_dir, f'control_ico6-{subj}.L.shape.gii')
    shutil.copyfile(src, control)

    patches = to_patches(ico6, config)                            # ico-6 -> ico-2 patch space

    ## demeaned in patch space
    patches = demean(patches)

    np.save(os.path.join(args.out_dir, f'subj_{subj}_patches.npy'), patches)
    print(f'patch space: {patches.shape}')

    
    rows = []
    for mode in args.modes:
        modifier = f'{mode}-{subj}'
        # same calls as recon_pipeline.py; input == "reconstruction", so no model effect
        if mode == 'lucas':
            save_reconstruction_lucas(args.out_dir, patches, patches, config, modifier)
            written, duplicate = f'original_{modifier}', f'reconstructed_{modifier}'
        else:
            save_reconstruction_samuel(args.out_dir, patches, patches, subj, config, modifier)
            written, duplicate = f'original_{modifier}', f'recon_{modifier}'

        # keep one copy under a clear name; the "reconstruction" copy is identical by construction
        out = os.path.join(args.out_dir, f'{mode}_ico6-{subj}.L.shape.gii')
        os.replace(os.path.join(args.out_dir, f'{written}.L.shape.gii'), out)
        os.remove(os.path.join(args.out_dir, f'{duplicate}.L.shape.gii'))

        back = load_metric(out)
        if back.shape != ico6.shape:
            raise ValueError(f'{mode}: wrote {back.shape}, expected {ico6.shape}')
        rows.append({'mode': mode, 'space': 'ico6', 'reference': 'input', **stats(ico6, back),
                     'n_darrays': len(nib.load(out).darrays)})

    write_rows(os.path.join(args.out_dir, 'roundtrip_ico6.csv'), rows)
    worst = max(r['max_abs_diff'] for r in rows)
    print('ico-6 round trip is lossless' if worst < 1e-5 else
          f'WARNING: ico-6 round trip changes values (max |diff| {worst:.3g})')


def compare(args, config):
    subj = args.subject
    find = lambda name: os.path.join(args.out_dir, f'{name}-{subj}_32k_fs_LR.L.shape.gii')

    control = load_metric(find('control_ico6'))
    rows = []
    for mode in args.modes:
        rows.append({'mode': mode, 'space': '32k', 'reference': 'control',
                     **stats(control, load_metric(find(f'{mode}_ico6')))})
    if len(args.modes) == 2:
        rows.append({'mode': 'lucas_vs_samuel', 'space': '32k', 'reference': 'samuel',
                     **stats(load_metric(find('samuel_ico6')), load_metric(find('lucas_ico6')))})

    write_rows(os.path.join(args.out_dir, 'roundtrip_32k.csv'), rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('step', choices=['prepare', 'compare'])
    p.add_argument('--config', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--subject', default='101107')
    p.add_argument('--data_path', default=DEFAULT_DATA_PATH, help='folder containing resampled_icos/')
    p.add_argument('--modes', default='lucas,samuel', help='comma-separated: lucas,samuel')
    args = p.parse_args()
    args.modes = [m for m in args.modes.split(',') if m]
    bad = set(args.modes) - set(MODES)
    if bad:
        p.error(f'unknown mode(s): {sorted(bad)}')

    with open(args.config) as f:
        config = yaml.safe_load(f)

    prepare(args, config) if args.step == 'prepare' else compare(args, config)
