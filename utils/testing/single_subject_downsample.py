import pandas as pd
import nibabel as nib
import numpy as np
import yaml
import os
import sys
import argparse
import glob

from sklearn.model_selection import train_test_split
from utils import ico_matrix_to_native_mesh

# COMMENT: FOR NOW, WE'RE WORKING WITH ONLY LEFT HEMISPHERE BRAIN DATA.
hemi = "LEFT"

ico_res = 6
ico_down_res = 2
down_num_vertices = 153 
down_num_patches = 320

patch_extraction_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/patch_extraction"
data_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/HCP_YA"
indices_mesh_triangles=pd.read_csv(f'{patch_extraction_path}/triangle_indices_ico_{ico_res}_sub_ico_{ico_down_res}.csv')

scans_id = 101107

def down(config):
    data = np.zeros((1, 1, down_num_patches, down_num_vertices)) # 1 == number of channels


    # load in the left side data from the HCPYA database we have on site
    L = f"{data_path}/resampled_icos/{scans_id}/{scans_id}_ico{ico_res}.L.shape.gii"
    loaded_L_hemi = np.array(nib.load(L).agg_data()) # in the future, w/ more channels we can change this

    '''
    R = f"{data_path}/resampled_icos/{idx}/{idx}_ico{ico_res}.R.shape.gii"
    loaded_R_hemi = np.array(nib.load(R).agg_data())
    '''

    ## downsampling from ico6 to ico2 using the extraction file
    for j in range(down_num_patches):
    
        indices_to_extract = indices_mesh_triangles[str(j)].to_numpy()
        data[0,:,j,:] = loaded_L_hemi[indices_to_extract]
        '''
        data[i+num_subjects,:,j,:] = loaded_R_hemi[indices_to_extract]
        '''

    np.save(f'subj_{scans_id}_L_data.npy', data)


def save_gifti(data, filename):
    gifti_file = nib.gifti.gifti.GiftiImage()
    gifti_file.add_gifti_data_array(nib.gifti.gifti.GiftiDataArray(data))
    nib.save(gifti_file,filename)


def up(resample_paradigm, config):

    ico_res = config['mesh_resolution']['ico_res']
    ico_down_res = config['mesh_resolution']['ico_down_res']
    num_channels = config['transformer']['num_channels']
    num_patches = config[f'sub_ico_{ico_down_res}']['num_patches']
    num_vertices = config[f'sub_ico_{ico_down_res}']['num_vertices']
    
    patch_extraction_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/patch_extraction"
    indices_mesh_triangles=pd.read_csv(f'{patch_extraction_path}/triangle_indices_ico_{ico_res}_sub_ico_{ico_down_res}.csv')


    def load_and_save_L(sphere, sphere_title, data):
        for i in range(num_patches):
            indices_to_extract = indices_mesh_triangles[str(i)].values
            sphere[indices_to_extract,:] = data[0,i,:,:].transpose()

        save_gifti(sphere, f"{sphere_title}.L.shape.gii")

    train_data = np.load(f'subj_{scans_id}_L_data.npy')
    
    if resample_paradigm == "lucas":
        train_data = train_data[np.newaxis, :, :, :]
        
        original_sphere = np.zeros((40962,1),dtype=np.float32)
        new_inputs = np.transpose(train_data,(0,2,1,3))

        load_and_save_L(original_sphere, f"upsampled_subject_luc_{scans_id}", new_inputs)

    elif resample_paradigm == "samuel":
        
        batch_sz = 1
        num_channels, num_patches, num_vert = train_data.shape
    
        mesh_ico6 = np.zeros([batch_sz, num_channels, 40962]) # forced to be 40962 to make ico6 verteces

        for b in range(batch_sz):
            for i in range(num_channels):
                for j in range(num_patches):
                    indices_to_insert = indices_mesh_triangles[str(j)].to_numpy()
                    mesh_ico6[b, i, indices_to_insert] = train_data[i, j, :]

        out = nib.GiftiImage()
        for b in range(batch_sz):
            for i in range(num_channels):
                out.add_gifti_data_array(nib.gifti.GiftiDataArray(mesh_ico6[b, i, :].astype("float32")))

        nib.save(out, f"upsampled_subject_samu_{scans_id}.L.shape.gii")


if __name__ == "__main__":
    config_file = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/config/hparams_recon.yml"
    with open(config_file) as f:
            config = yaml.safe_load(f)

    down(config)
    up("lucas", config)