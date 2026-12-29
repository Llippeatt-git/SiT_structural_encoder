'''
PCA baseline for the reconstruction model: how well can a purely linear autoencoder, fit on
the training subjects only, reconstruct validation subjects?

Uses the same data loading, normalization, cortex mask and per-subject correlation as
tools/recon_pipeline.py, so val_corr here is directly comparable with val_corr in W&B.
The test set is not evaluated.

Usage:  python3 utils/pca_baseline.py --config config/hparams_recon.yml
'''

import os
import sys
import argparse
import yaml
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from utils.utils import get_dataloaders, calculate_correlation, cortex_mask, masked_mae


def score(target, recon, group_mean):
    '''mean per-subject corr, same after removing the train mean, and MAE'''
    corr = np.nanmean(calculate_correlation([target], [recon]))
    corr_ind = np.nanmean(calculate_correlation([target - group_mean], [recon - group_mean]))
    return corr, corr_ind, masked_mae(target, recon)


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

    # [B, C, N, V] -> [B, n_cortex]
    cortex = cortex_mask(train)
    train, val = train[:, cortex], val[:, cortex]

    # fit on train only
    mean = train.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(train - mean, full_matrices=False)
    rank = int((S > S[0] * 1e-5).sum())     # at most n_train - 1
    explained = np.cumsum(S ** 2) / np.sum(S ** 2)

    z_train = (train - mean) @ Vt.T
    z_val = (val - mean) @ Vt.T

    print(f'\ntrain {train.shape}, val {val.shape}, max components {rank}')
    print(f'baseline val MAE (predict train mean): {masked_mae(val, mean):.4f}\n')
    print(f'{"k":>5} {"train var":>10} {"train_corr":>11} {"val_corr":>9} {"val_corr_ind":>13} {"val_mae":>8}')

    ks = [k for k in (1, 5, 10, 25, 50, 100, 200, 300, 400, 500, 600) if k < rank] + [rank]
    for k in ks:
        train_corr, _, _ = score(train, z_train[:, :k] @ Vt[:k] + mean, mean)
        val_corr, val_ind, val_mae = score(val, z_val[:, :k] @ Vt[:k] + mean, mean)
        print(f'{k:>5} {explained[k - 1]:>10.3f} {train_corr:>11.4f} {val_corr:>9.4f} {val_ind:>13.4f} {val_mae:>8.4f}')
