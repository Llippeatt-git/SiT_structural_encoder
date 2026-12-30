'''
Resampling round-trip test for ONE subject, with no model in the loop.

    ico-6 metric (resampled_icos)  --patch-->  [C, 320, 153] (ico-2 patch space)
                                   --unpatch (lucas | samuel)-->  ico-6 .shape.gii
    (single_subject.sh then resamples every ico-6 file to the subject's 32k_fs_LR sphere)

The unpatch step uses the SAME functions the pipeline uses at test time
(utils.save_reconstruction_lucas / save_reconstruction_samuel), with the patched data passed
as both "input" and "reconstruction". Any difference between the modes, or between a mode
and the untouched input, therefore comes from resampling, not from the model.

With --demean, the subject is demeaned in patch space exactly as the pipeline demeans a
test subject (utils.demean: cortex-only per-subject z-score if training.subject_norm, then
minus the TRAIN vertex-wise mean map, medial wall = 0). The train set is loaded from
data.path_to_workdir/train_L_data.npy for that mean map; a single subject cannot supply it.

Two sub-commands:
    prepare  - patch, (demean,) unpatch with each mode, check the ico-6 round trip, write ico-6 files
    compare  - after wb_command, compare the 32k files with each other

Outputs in --out_dir:
    control_ico6-<subj>.L.shape.gii      the reference: the untouched input (copied), or with
                                         --demean the demeaned subject written straight to ico-6
    raw_ico6-<subj>.L.shape.gii          --demean only: the untouched input, for side-by-side viewing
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

# this file lives in utils/testing/. Put the repo root first on sys.path so `utils.utils`
# resolves the same way as in recon_pipeline.py, and drop utils/ if it is on the path (when
# run from there, utils/utils.py would shadow the `utils` folder, a namespace package).
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
UTILS_DIR = os.path.join(REPO_ROOT, 'utils')
sys.path = [REPO_ROOT] + [p for p in sys.path if os.path.abspath(p or os.curdir) != UTILS_DIR]
from utils.utils import demean, save_reconstruction_lucas, save_reconstruction_samuel  # noqa: E402

MODES = ('lucas', 'samuel')
DEFAULT_DATA_PATH = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/HCP_YA"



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


def from_patches(patches, config):
    '''[C, num_patches, num_vertices] -> [40962, C], the inverse of to_patches. Written here
    independently of the lucas/samuel exporters so it can serve as their reference.'''
    idx = patch_indices(config)
    ico6 = np.zeros((40962, patches.shape[0]), dtype=np.float64)
    for j in range(patches.shape[1]):
        ico6[idx[str(j)].to_numpy()] = patches[:, j, :].T
    return ico6


def demean_subject(patches, config):
    '''Demean one subject [C, N, V] as the pipeline demeans a test subject.'''
    train_path = os.path.join(config['data']['path_to_workdir'], 'train_L_data.npy')
    train = np.load(train_path)
    train_label = np.load(os.path.join(config['data']['path_to_workdir'], 'train_L_labels.npy'))
    subject_norm = config['training'].get('subject_norm', True)
    print(f'demeaning against {train_path} {train.shape} (subject_norm={subject_norm})')
    one = patches[np.newaxis]                                     # [1, C, N, V], like a test subject
    left = np.zeros((1, 1))                                       # this script only handles .L. files
    _, _, one, _ = demean(train, one, one, subject_norm, train_label, left, left)
    return one[0].astype(np.float32)


def save_metric(data, path):
    '''[40962, C] -> GIFTI metric, one float32 array per channel.'''
    img = nib.GiftiImage()
    for c in range(data.shape[1]):
        img.add_gifti_data_array(nib.gifti.GiftiDataArray(data[:, c].astype(np.float32)))
    nib.save(img, path)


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
    patches = to_patches(ico6, config)                            # ico-6 -> ico-2 patch space

    if args.demean:
        # demeaned in patch space, as in training; the reference is now the demeaned subject
        shutil.copyfile(src, os.path.join(args.out_dir, f'raw_ico6-{subj}.L.shape.gii'))
        patches = demean_subject(patches, config)
        ico6 = from_patches(patches, config)
        save_metric(ico6, control)
    else:
        shutil.copyfile(src, control)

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
        rows.append({'mode': mode, 'space': 'ico6', 'demeaned': args.demean,
                     'reference': 'control', **stats(ico6, back),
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
        rows.append({'mode': mode, 'space': '32k', 'demeaned': args.demean, 'reference': 'control',
                     **stats(control, load_metric(find(f'{mode}_ico6')))})
    if len(args.modes) == 2:
        rows.append({'mode': 'lucas_vs_samuel', 'space': '32k', 'demeaned': args.demean, 'reference': 'samuel',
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
    p.add_argument('--demean', action='store_true',
                   help='demean the subject as in training (needs data.path_to_workdir/train_L_data.npy)')
    args = p.parse_args()
    args.modes = [m for m in args.modes.split(',') if m]
    bad = set(args.modes) - set(MODES)
    if bad:
        p.error(f'unknown mode(s): {sorted(bad)}')

    with open(args.config) as f:
        config = yaml.safe_load(f)

    prepare(args, config) if args.step == 'prepare' else compare(args, config)
