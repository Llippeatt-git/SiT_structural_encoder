import pandas as pd
import nibabel as nib
import numpy as np
import yaml
import os
import sys
import torch
from datetime import datetime
import argparse
import time

sys.path.append('./')
sys.path.append('../')
sys.path.append('../../')

from einops.layers.torch import Rearrange
from einops import rearrange

from models.samuel_autoencoder import SurfaceImageTransformer_ICArecon
from utils import get_dataloaders, calculate_correlation, display_single_scatter


def main(config):


    dim = config['transformer']['dim']
    dim_head = config['transformer']['dim_head']
    depth = config['transformer']['depth']
    heads = config['transformer']['heads']
    emb_dropout = config['transformer']['emb_dropout']
    dropout = config['transformer']['dropout']
    latent_dim= config['transformer']['latent_dim']

    data_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/HCP_YA"
    train_loader, val_loader, test_loader = get_dataloaders(data_path, config)

    m = SurfaceImageTransformer_ICArecon(dim=192, depth=6, heads=4, num_patches=320, num_vertices=153, num_channels=1)
    print(sum(p.numel() for p in m.parameters()) / 1e9, "B params")


    for i in train_loader:
        print(i)
        break


if __name__ == "__main__":
    config_file = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/config/hparams_recon.yml"
    with open(config_file) as f:
        config = yaml.safe_load(f)

    main(config)