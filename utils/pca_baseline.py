'''
PCA baseline for the reconstruction model: how well can a purely linear autoencoder, fit on
the training subjects only, reconstruct validation subjects?

Uses the same data loading, normalization, cortex mask and per-subject correlation as
tools/recon_pipeline.py, so val_corr here is directly comparable with val_corr in W&B.
The test set is not evaluated.

Two versions:
  global PCA: one PCA over the whole cortex (at most n_train - 1 components)
  patch PCA:  a separate PCA inside each patch, no information shared between patches.
              Latent size = components summed over patches; compare it with the model at the
              SAME latent size. With enough components per patch it copies the input exactly,
              so a high score at a large latent means nothing.

Usage:  python3 utils/pca_baseline.py --config config/hparams_recon.yml
'''

import os
import sys
import argparse
import yaml
import numpy as np

# replaces utils/ (this script's folder) on the path: with it there, utils.py hides the utils folder
sys.path[0] = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

from utils.utils import get_dataloaders, calculate_correlation, cortex_mask, hemisphere_index, masked_mae


def score(target, recon, group_mean, mask):
    '''mean per-subject corr, same after removing the train mean, and MAE, each row over its own cortex'''
    corr = np.nanmean(calculate_correlation([target], [recon], mask))
    corr_ind = np.nanmean(calculate_correlation([target - group_mean], [recon - group_mean], mask))
    return corr, corr_ind, masked_mae(target, recon, mask)


def patch_pca(train, val, mean, patch_id, ks):
    '''
    Separate PCA per patch, fit on train. patch_id: patch of each column of train / val.
    Yields (k, latent size, train recon, val recon) for each k components per patch.
    '''
    fits = []
    for patch in np.unique(patch_id):
        cols = np.flatnonzero(patch_id == patch)
        _, _, Vt = np.linalg.svd(train[:, cols] - mean[:, cols], full_matrices=False)
        fits.append((cols, Vt))

    for k in ks:
        train_rec, val_rec = np.empty_like(train), np.empty_like(val)
        latent = 0
        for cols, Vt in fits:
            V = Vt[:k]                      # patches on the medial wall edge may have fewer than k
            latent += len(V)
            m = mean[:, cols]
            train_rec[:, cols] = (train[:, cols] - m) @ V.T @ V + m
            val_rec[:, cols] = (val[:, cols] - m) @ V.T @ V + m
        yield k, latent, train_rec, val_rec


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='PCA reconstruction baseline')
    parser.add_argument('--config', type=str, required=True,
                        help='the config of the run to compare with (its hparams.yml is best)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config['training']['num_workers'] = 0   # the loaders are only used to get the arrays

    train_loader, val_loader, _ = get_dataloaders(config['data']['path_to_workdir'], config)
    train = train_loader.dataset.tensors[0].numpy()
    val = val_loader.dataset.tensors[0].numpy()

    train_hemi = hemisphere_index(train_loader.dataset.tensors[1].numpy())
    val_hemi = hemisphere_index(val_loader.dataset.tensors[1].numpy())

    # One PCA for both hemispheres, like the model. Columns: positions that are cortex in either
    # one, [B, C, N, V] -> [B, n_cols]. Scores use each row's own hemisphere mask.
    masks = cortex_mask(train, train_hemi)          # [2, C, N, V]
    cortex = masks.any(axis=0)
    train, val = train[:, cortex], val[:, cortex]
    train_mask, val_mask = masks[:, cortex][train_hemi], masks[:, cortex][val_hemi]

    # fit on train only
    mean = train.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(train - mean, full_matrices=False)
    rank = int((S > S[0] * 1e-5).sum())     # at most n_train - 1
    explained = np.cumsum(S ** 2) / np.sum(S ** 2)

    z_train = (train - mean) @ Vt.T
    z_val = (val - mean) @ Vt.T

    print(f'\ntrain {train.shape}, val {val.shape}, max components {rank}')
    print(f'baseline val MAE (predict train mean): {masked_mae(val, mean, val_mask):.4f}\n')
    print('GLOBAL PCA (latent size = k)')
    print(f'{"k":>5} {"train var":>10} {"train_corr":>11} {"val_corr":>9} {"val_corr_ind":>13} {"val_mae":>8}')

    ks = [k for k in (1, 5, 10, 25, 50, 100, 200, 300, 400, 500, 600) if k < rank] + [rank]
    for k in ks:
        train_corr, _, _ = score(train, z_train[:, :k] @ Vt[:k] + mean, mean, train_mask)
        val_corr, val_ind, val_mae = score(val, z_val[:, :k] @ Vt[:k] + mean, mean, val_mask)
        print(f'{k:>5} {explained[k - 1]:>10.3f} {train_corr:>11.4f} {val_corr:>9.4f} {val_ind:>13.4f} {val_mae:>8.4f}')

    # patch index of every cortex position, in the order train[:, cortex] uses
    patch_id = np.nonzero(cortex)[1]
    latent_dim = config['transformer']['latent_dim']

    print(f'\nPATCH PCA (k per patch; compare at latent size close to the model\'s {latent_dim})')
    print(f'{"k":>5} {"latent":>10} {"train_corr":>11} {"val_corr":>9} {"val_corr_ind":>13} {"val_mae":>8}')
    for k, latent, train_rec, val_rec in patch_pca(train, val, mean, patch_id, (1, 2, 3, 4, 5, 6, 8, 12, 16, 24)):
        train_corr, _, _ = score(train, train_rec, mean, train_mask)
        val_corr, val_ind, val_mae = score(val, val_rec, mean, val_mask)
        print(f'{k:>5} {latent:>10} {train_corr:>11.4f} {val_corr:>9.4f} {val_ind:>13.4f} {val_mae:>8.4f}')
