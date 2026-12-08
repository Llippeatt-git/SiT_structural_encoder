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

def demean(train, val, test, eps=1e-8):

    def subject_normalize(x, eps=1e-8):
        ## normalize by mean per subject
        # [B, C, N, V] --> [B, 1, 1, 1] 
        mean = x.mean(axis=(1,2,3), keepdims=True)
        std = x.std(axis=(1,2,3), keepdims=True)
        return (x - mean) / (std + eps)

    # per-subject normalization
    train = subject_normalize(train, eps)
    val = subject_normalize(val, eps)
    test = subject_normalize(test, eps)

    ## take the average of each vertex across subjects (work with inter-subject vertices)
    # [B, C, N, V] --> [1, C, N, V]
    vertexwise_mean_map = train.mean(axis = 0, keepdims=True)
    #vertexwise_std_map = train.std(axis = 0, keepdims=True)
    print(f"vertex mean map dims: {vertexwise_mean_map.shape}")
    
    # demeaning here
    train = (train - vertexwise_mean_map)
    val = (val - vertexwise_mean_map)
    test = (test - vertexwise_mean_map)
    return train, val, test


def get_dataloaders(data_path, config):
    # loading and normalizing already processed and patched cortical surfaces. 

    bs = config['training']['bs']
    bs_val = config['training']['bs_val']


    train_data = np.load(os.path.join(data_path,'train_L_data.npy'))
    train_label = np.load(os.path.join(data_path,'train_L_labels.npy'))
    train_subjects = np.load(os.path.join(data_path, 'train_L_subjects.npy'))

    val_data = np.load(os.path.join(data_path,'validation_L_data.npy'))
    val_label = np.load(os.path.join(data_path,'validation_L_labels.npy'))
    val_subjects = np.load(os.path.join(data_path, 'validation_L_subjects.npy'))

    test_data = np.load(os.path.join(data_path,'test_L_data.npy'))
    test_label = np.load(os.path.join(data_path,'test_L_labels.npy'))
    test_subjects = np.load(os.path.join(data_path, 'test_L_subjects.npy'))
    
    train_data, val_data, test_data = demean(train_data, val_data, test_data)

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
                                                    num_workers=16)
    
    val_data_dataset = torch.utils.data.TensorDataset(torch.from_numpy(val_data).float(),
                                                      torch.from_numpy(val_label).float(),
                                                      torch.from_numpy(val_subjects).float())

 
    val_loader = torch.utils.data.DataLoader(val_data_dataset,
                                            batch_size = bs_val,
                                            shuffle=False,
                                            num_workers=16)

    test_data_dataset = torch.utils.data.TensorDataset(torch.from_numpy(test_data).float(),
                                                       torch.from_numpy(test_label).float(),
                                                       torch.from_numpy(test_subjects).float())

    test_loader = torch.utils.data.DataLoader(test_data_dataset,
                                            batch_size = bs_val,
                                            shuffle=False,
                                            num_workers=16)
    
    return train_loader, val_loader, test_loader





## per-subject pearson correlation
def calculate_correlation(target, predicted):
    t = np.concatenate(target)
    p = np.concatenate(predicted)
    n_subjects = t.shape[0]

    t = t.reshape(n_subjects, -1)   # already demeaned
    p = p.reshape(n_subjects, -1)     # demeaned the same way

    
    r = stats.pearsonr(t, p, axis = 1).statistic

    return r


def individual_correlation(targets, preds, group_mean):
    '''
    Per-subject Pearson r after subtracting the train vertex-wise mean from BOTH
    target and prediction. Unlike the raw correlation, this is ~0 for a model that
    only outputs the group mean, so it measures whether individual differences
    (what the latent needs to carry for cross-modal translation) are reconstructed.
    
    ~ got from claude
    
    '''
    t = [x - group_mean for x in targets]
    p = [x - group_mean for x in preds]
    return np.nanmean(calculate_correlation(t, p))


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


def save_reconstruction_lucas(save_folder, recons,
                                inputs,
                                config,
                                modifier=None
                                ):

    def load_and_save_L(sphere, sphere_title, data):
        for i in range(num_patches):
            indices_to_extract = indices_mesh_triangles[str(i)].values
            sphere[indices_to_extract,:] = data[0,i,:,:].transpose()

        save_gifti(sphere, os.path.join(folder_to_save_model,f"{sphere_title}.L.shape.gii"))



    folder_to_save_model = save_folder
    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    num_channels = config['transformer']['num_channels']
    num_patches = config[f'sub_ico_{ico_down_res}']['num_patches']
    num_vertices = config[f'sub_ico_{ico_down_res}']['num_vertices']
    
    patch_extraction_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/patch_extraction"
    indices_mesh_triangles=pd.read_csv(f'{patch_extraction_path}/triangle_indices_ico_{ico_res}_sub_ico_{ico_down_res}.csv')

    ## return subjects to dims [1, C, N, V] for interoperability
    inputs = inputs[np.newaxis, :, :, :]
    recons = recons[np.newaxis, :, :, :]


    original_sphere = np.zeros((40962,num_channels),dtype=np.float32)
    new_inputs = np.transpose(inputs,(0,2,1,3))
    #save_gifti(original_sphere, os.path.join(folder_to_save_model,f"original_{file_metadata}.R.shape.gii"))

    reconstructed_sphere = np.zeros((40962,num_channels),dtype=np.float32)
    new_recons = np.transpose(recons, (0,2,1,3))
    #save_gifti(reconstructed_sphere, os.path.join(folder_to_save_model,f'recon_{file_metadata}.R.shape.gii'))

    load_and_save_L(original_sphere, f"original_{modifier}", new_inputs)
    load_and_save_L(reconstructed_sphere, f"reconstructed_{modifier}", new_recons)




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
    if ico06_sphere is None:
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