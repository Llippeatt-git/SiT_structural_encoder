import os
import argparse
import yaml
import sys
from datetime import datetime

import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from scipy import stats
import subprocess

import matplotlib.pyplot as plt
import seaborn as sns

##############################
### PRE-TRAINING #############
##############################

def hemisphere_index(labels):
    '''Stored labels ([B, 1], 0 = L, 1 = R) -> [B] ints, to pick each row's map from a [2, C, N, V] array.'''
    if isinstance(labels, torch.Tensor):
        return labels.reshape(-1).long()
    return np.asarray(labels).reshape(-1).astype(np.int64)


def demean(train, val, test, subject_norm, train_label, val_label, test_label, eps=1e-8):
    '''
    Per-subject z-score over cortex, then subtract the train vertex-wise mean map. Done
    separately for each hemisphere (labels: 0 = L, 1 = R), so left/right differences are not
    left in the data as if they were individual differences.

    The medial wall (no cortex, stored as 0 in HCP data) is excluded: it is found as the
    positions that are exactly 0 in EVERY training row of that hemisphere, left out of each
    row's mean and SD, and set back to 0 in the output. Including it would make each subject's
    SD track their mean thickness and would leave subject-specific, non-anatomical values on
    the wall. The same (train-derived) masks and mean maps are applied to val and test.

    Returns train, val, test and the mean maps, [2, C, N, V] (index 0 = L, 1 = R).
    '''
    splits = [train, val, test]
    hemis = [hemisphere_index(x) for x in (train_label, val_label, test_label)]
    out = [np.zeros_like(x) for x in splits]
    mean_maps = np.zeros((2,) + train.shape[1:], dtype=train.dtype)

    for h, name in enumerate(('L', 'R')):
        rows = [hemi == h for hemi in hemis]
        if not rows[0].any():
            if rows[1].any() or rows[2].any():
                raise ValueError(f"val/test have hemisphere {name} but train does not")
            continue

        # [B, C, N, V] --> [1, C, N, V], False on this hemisphere's medial wall
        cortex = (train[rows[0]] != 0).any(axis=0, keepdims=True)
        n_cortex = int(cortex.sum())   # python int, so float32 input stays float32
        print(f"hemisphere {name}: medial wall, {1 - cortex.mean():.2%} of positions, excluded from normalisation")

        def subject_normalize(x):
            ## z-score each row over its cortical positions only
            # [B, C, N, V] --> [B, 1, 1, 1]
            mean = (x * cortex).sum(axis=(1,2,3), keepdims=True) / n_cortex
            std = np.sqrt((((x - mean) * cortex) ** 2).sum(axis=(1,2,3), keepdims=True) / n_cortex)
            return np.where(cortex, (x - mean) / (std + eps), 0)

        data = [x[r] for x, r in zip(splits, rows)]
        if subject_norm == True:
            data = [subject_normalize(x) for x in data]

        ## average of each vertex across this hemisphere's training rows
        # [B, C, N, V] --> [1, C, N, V]  (0 on the medial wall, since every row is 0 there)
        mean_map = data[0].mean(axis=0, keepdims=True)
        mean_maps[h] = mean_map[0]

        # demeaning here; keep the medial wall at exactly 0
        for o, x, r in zip(out, data, rows):
            o[r] = np.where(cortex, x - mean_map, 0)

    print(f"vertex mean maps dims: {mean_maps.shape}")
    return out[0], out[1], out[2], mean_maps


def check_hemisphere_labels(labels, subjects, split):
    '''
    Labels hold the hemisphere (0 = L, 1 = R). Stop if they cannot be that, e.g. arrays saved
    before the change, where they held sex: a subject's two rows then share one label.
    '''
    labels, subjects = np.ravel(labels), np.ravel(subjects)
    rows = np.stack([subjects, labels], axis=1)
    if not np.isin(labels, (0, 1)).all() or len(np.unique(rows, axis=0)) != len(rows):
        raise ValueError(f"{split} labels are not hemispheres (0 = L, 1 = R, one row per subject and "
                         f"hemisphere); rerun utils/brain_ico_downsample_and_save_raw.ipynb")


def get_dataloaders(data_path, config):
    # loading and normalizing already processed and patched cortical surfaces. 
    num_workers = config['training']['num_workers']
    bs = config['training']['bs']
    bs_val = config['training']['bs_val']
    subject_norm = config['training']['subject_norm']

    train_data = np.load(os.path.join(data_path,'train_L_data.npy'))
    train_label = np.load(os.path.join(data_path,'train_L_labels.npy'))
    train_subjects = np.load(os.path.join(data_path, 'train_L_subjects.npy'))

    val_data = np.load(os.path.join(data_path,'validation_L_data.npy'))
    val_label = np.load(os.path.join(data_path,'validation_L_labels.npy'))
    val_subjects = np.load(os.path.join(data_path, 'validation_L_subjects.npy'))

    test_data = np.load(os.path.join(data_path,'test_L_data.npy'))
    test_label = np.load(os.path.join(data_path,'test_L_labels.npy'))
    test_subjects = np.load(os.path.join(data_path, 'test_L_subjects.npy'))

    check_hemisphere_labels(train_label, train_subjects, 'train')
    check_hemisphere_labels(val_label, val_subjects, 'validation')
    check_hemisphere_labels(test_label, test_subjects, 'test')
    
    train_data, val_data, test_data, _ = demean(train_data, val_data, test_data, subject_norm,
                                                 train_label, val_label, test_label)

    print("train data sample : ", train_data[0][0:10])

    ## for overfit testing
    #train_data = train_data[:32]
    #train_label = train_label[:64]
    #val_data = train_data
    #val_label = train_label
    #test_data = train_data
    #test_data = train_label

    print('training data: {}'.format(train_data.shape))
    print('validation data: {}'.format(val_data.shape))
    print('testing data: {}'.format(test_data.shape))
    print('')

    train_data_dataset = torch.utils.data.TensorDataset(torch.from_numpy(train_data).float(),
                                                        torch.from_numpy(train_label).float(),
                                                        torch.from_numpy(train_subjects).float())

    train_loader = torch.utils.data.DataLoader(train_data_dataset,
                                                    batch_size = bs,
                                                    shuffle=True,
                                                    num_workers=num_workers)
    
    val_data_dataset = torch.utils.data.TensorDataset(torch.from_numpy(val_data).float(),
                                                      torch.from_numpy(val_label).float(),
                                                      torch.from_numpy(val_subjects).float())

 
    val_loader = torch.utils.data.DataLoader(val_data_dataset,
                                            batch_size = bs_val,
                                            shuffle=False,
                                            num_workers=num_workers)

    test_data_dataset = torch.utils.data.TensorDataset(torch.from_numpy(test_data).float(),
                                                       torch.from_numpy(test_label).float(),
                                                       torch.from_numpy(test_subjects).float())

    test_loader = torch.utils.data.DataLoader(test_data_dataset,
                                            batch_size = bs_val,
                                            shuffle=False,
                                            num_workers=num_workers)
    
    return train_loader, val_loader, test_loader





def cortex_mask(train_data, train_label):
    '''
    Boolean [2, C, N, V] mask, one per hemisphere (0 = L, 1 = R): True on cortex, False on the
    medial wall. Medial wall = positions that are exactly 0 in every training row of that hemisphere.

    Index with the labels to get one mask per row: mask[hemisphere_index(labels)] -> [B, C, N, V].
    '''
    hemi = hemisphere_index(train_label)
    return np.stack([(train_data[hemi == h] != 0).any(axis=0) for h in (0, 1)])


def group_mean_maps(train_data, train_label):
    '''Train vertex-wise mean per hemisphere, [2, C, N, V] (0 = L, 1 = R; zeros if there are no rows).'''
    hemi = hemisphere_index(train_label)
    maps = np.zeros((2,) + train_data.shape[1:], dtype=train_data.dtype)
    for h in np.unique(hemi):
        maps[h] = train_data[hemi == h].mean(axis=0)
    return maps


## per-subject pearson correlation
def calculate_correlation(target, predicted, mask=None):
    '''
    Per-row Pearson r. target, predicted: lists of batches. mask (bool, one row per data row,
    e.g. cortex_mask(...)[hemisphere_index(labels)]) restricts each row to its own cortex.
    '''
    t = np.concatenate(target)
    p = np.concatenate(predicted)
    n_subjects = t.shape[0]

    if mask is not None:
        # rows can have different numbers of cortical positions, so one at a time
        assert mask.shape == t.shape, f"mask {mask.shape} must have one row per data row {t.shape}"
        return np.array([stats.pearsonr(t[i][mask[i]], p[i][mask[i]]).statistic for i in range(n_subjects)])

    t = t.reshape(n_subjects, -1)   # already demeaned
    p = p.reshape(n_subjects, -1)     # demeaned the same way

    
    r = stats.pearsonr(t, p, axis = 1).statistic

    return r


def individual_correlation(targets, preds, group_mean, mask=None):
    '''
    Per-subject Pearson r after subtracting the train vertex-wise mean from BOTH
    target and prediction. Unlike the raw correlation, this is ~0 for a model that
    only outputs the group mean, so it measures whether individual differences
    (what the latent needs to carry for cross-modal translation) are reconstructed.
    group_mean: [1, C, N, V], or one row per data row (each row's own hemisphere mean).
    mask: see calculate_correlation.
    
    ~ got from claude
    
    '''
    t = np.concatenate(targets) - group_mean
    p = np.concatenate(preds) - group_mean
    return np.nanmean(calculate_correlation([t], [p], mask))


def masked_mae(target, predicted, mask=None):
    '''Mean |target - predicted|, over cortex only if mask (one row per data row) is given.'''
    d = np.abs(target - predicted)
    return float(np.mean(d[mask] if mask is not None else d))


##############################
### POST-TRAINING ############
##############################

def display_single_scatter(true, pred, name):

    true = true.reshape(len(true), -1)
    pred = pred.reshape(len(pred), -1)
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pred, true, s=1, alpha=0.2, linewidths=0, rasterized=True)

    lims = [min(pred.min(), true.min()), max(pred.max(), true.max())]
    ax.plot(lims, lims, "k--", lw=0.8)   # y = x reference line
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_aspect("equal")

    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(f"r = {np.corrcoef(pred, true)[0, 1]:.3f}")
    plt.tight_layout()
    plt.savefig(f"{name}", dpi=200)
    #plt.show()



####### LUCAS RESAMPLING ####################################################

def save_gifti(data, filename):
    gifti_file = nib.gifti.gifti.GiftiImage()
    gifti_file.add_gifti_data_array(nib.gifti.gifti.GiftiDataArray(data))
    nib.save(gifti_file,filename)


def save_reconstruction_lucas(save_folder, recon,
                                input,
                                config,
                                modifier=None,
                                hemi='L'
                                ):
    '''hemi ('L' or 'R') only sets the file name; ico-6 vertex order is the same for both.'''
    assert hemi in ('L', 'R'), f"hemi must be 'L' or 'R', got {hemi!r}"

    def load_and_save(sphere, sphere_title, data):
        for i in range(num_patches):
            indices_to_extract = indices_mesh_triangles[str(i)].values
            sphere[indices_to_extract,:] = data[0,i,:,:].transpose()

        save_gifti(sphere, os.path.join(folder_to_save_model,f"{sphere_title}.{hemi}.shape.gii"))



    folder_to_save_model = save_folder
    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    num_channels = config['transformer']['num_channels']
    num_patches = config[f'sub_ico_{ico_down_res}']['num_patches']
    num_vertices = config[f'sub_ico_{ico_down_res}']['num_vertices']
    
    patch_extraction_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/patch_extraction"
    indices_mesh_triangles=pd.read_csv(f'{patch_extraction_path}/triangle_indices_ico_{ico_res}_sub_ico_{ico_down_res}.csv')

    ## return subjects to dims [1, C, N, V] for interoperability
    inputs = input[np.newaxis, :, :, :]
    recons = recon[np.newaxis, :, :, :]

    original_sphere = np.zeros((40962,num_channels),dtype=np.float32)
    new_inputs = np.transpose(inputs,(0,2,1,3))
    #save_gifti(original_sphere, os.path.join(folder_to_save_model,f"original_{file_metadata}.R.shape.gii"))

    reconstructed_sphere = np.zeros((40962,num_channels),dtype=np.float32)
    new_recons = np.transpose(recons, (0,2,1,3))
    #save_gifti(reconstructed_sphere, os.path.join(folder_to_save_model,f'recon_{file_metadata}.R.shape.gii'))

    load_and_save(original_sphere, f"original_{modifier}", new_inputs)
    load_and_save(reconstructed_sphere, f"reconstructed_{modifier}", new_recons)




####### SAMUEL RESAMPLING ####################################################

def save_reconstruction_samuel(save_folder, recons,
                                inputs,
                                subject_id,
                                config,
                                modifier=None
                                ):

    folder_to_save_model = save_folder
    outpath_origin = ico_matrix_to_native_mesh(inputs, 
                              subject_id,
                              config, 
                              os.path.join(folder_to_save_model,f"original_{modifier}.L.shape.gii"))
    print(f"Original {subject_id} resampled to {outpath_origin}")

    outpath_recon = ico_matrix_to_native_mesh(recons, 
                              subject_id,
                              config,
                              os.path.join(folder_to_save_model,f"recon_{modifier}.L.shape.gii"))
    print(f"Reconstructed {subject_id} resampled to {outpath_recon}")




###### NOT IN USE RN ###############
def resample_to_native(metric_in=None,
                       ico06_sphere=None,
                       subject_sphere=None,
                       method="BARYCENTRIC",
                       metric_out=None,
    ):
    cmd = [
        "wb_command", "-metric-resample",
        metric_in,
        ico06_sphere,
        subject_sphere,
        method,
        metric_out] #TODO "-metric", "CORTEX_LEFT"

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"wb command failed. See below:\n{result.stderr}")

    ext = os.path.splitext(os.path.basename(metric_in))[1]
    metric_out_dscalar_ver = metric_in.replace(ext, '.dscalar.nii')
    cmd = [
        "wb_command",
        "-cifti-create-dense-scalar",
        metric_out_dscalar_ver,
        "-left-metric",
        metric_out]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"wb command failed. See below:\n{result.stderr}")

    print(result.stdout)
    return metric_out


def ico_matrix_to_native_mesh(input_mat, subject_id, config,
                              out_fpath=None):
    

    if input_mat.ndim > 3:
        input_mat = input_mat.squeeze()

    batch_sz = 1
    num_channels, num_patches, num_vert = input_mat.shape
    # print(f"C:{num_channels}, P:{num_patches} V:{num_vert}")

    main_root=f"/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder"
    main_ico_path=f"{main_root}/patch_extraction"
    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    num_channels = config['transformer']['num_channels']
    num_patches = config[f'sub_ico_{ico_down_res}']['num_patches']
    num_vertices = config[f'sub_ico_{ico_down_res}']['num_vertices']

    tri_indices_ico6subico2_fpath=f"{main_ico_path}/triangle_indices_ico_6_sub_ico_{ico_down_res}.csv"

    indices_mesh_triangles = pd.read_csv(tri_indices_ico6subico2_fpath)
    mesh_ico6 = np.zeros([batch_sz, num_channels, 40962]) # forced to be 40962 to make ico6 verteces

    for b in range(batch_sz):
        for i in range(num_channels):
            for j in range(num_patches):
                indices_to_insert = indices_mesh_triangles[str(j)].to_numpy()
                mesh_ico6[b, i, indices_to_insert] = input_mat[i, j, :]

    out = nib.GiftiImage()
    for b in range(batch_sz):
        for i in range(num_channels):
            out.add_gifti_data_array(nib.gifti.GiftiDataArray(mesh_ico6[b, i, :].astype("float32")))

    #turn to native space
    ico06_sphere = f"{main_root}/surfaces/ico-6.L.surf.gii"
    
    subject_sphere = f"/ceph/chpc/rcif_datasets/hcpya/S1200/{subject_id}/MNINonLinear/fsaverage_LR32k/${subject_id}.L.sphere.32k_fs_LR.surf.gii"

    #ext = os.path.splitext(os.path.basename(out_fpath))[1]
    # out_fpath_new = out_fpath.replace(ext, '.dscalar.nii')
    #out_fpath = out_fpath.replace(ext, '.gii')
    #out.to_filename(out_fpath)

    nib.save(out, out_fpath)


    ## NOTE: we dont use resample_to_native in python since resampling is all handled on the bash level 

    #resample_to_native(
    #    metric_in=out_fpath, ico06_sphere=ico06_sphere,
    #    subject_sphere=subject_sphere,
    #    metric_out=out_fpath)

    return out_fpath