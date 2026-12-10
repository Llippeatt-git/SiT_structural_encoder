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

from models.samuel_autoencoder import SurfaceImageTransformer
from utils import get_dataloaders, calculate_correlation, display_single_scatter



device = torch.device("cuda:{}".format(gpu) if torch.cuda.is_available() else "cpu")


def main(config):


    dim = config['transformer']['sit_dim']
    dim_head = config['transformer']['dim_head']
    depth = config['transformer']['depth']
    heads = config['transformer']['heads']
    emb_dropout = config['transformer']['emb_dropout']
    dropout = config['transformer']['dropout']
    latent_dim= config['transformer']['latent_dim']

    data_path = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/HCP_YA"
    train_loader, val_loader, test_loader = get_dataloaders(data_path, config)

    model = SurfaceImageTransformer(
                        dim=dim, 
                        depth=depth,
                        heads=heads,
                        num_patches = 320,
                        latent_dim = latent_dim, #parcellation
                        num_channels = 1,
                        num_vertices = 153,
                        dim_head = dim_head,
                        dropout = dropout,
                        emb_dropout = emb_dropout,
                        )

    epochs = 1
    for epoch in range(epochs):

        # ---------------- TRAINING ----------------
        model.train()

        targets_ = []
        preds_ = []
        train_loss_sum = 0.0
        grad_norm_sum = 0.0

        for i, data in enumerate(train_loader):
            inputs, labels, _ = data[0].to(device).float(), data[1].to(device).float(), data[2].to(device).float()
            

            outputs = model(inputs)

            print(outputs[0].shape)
            break


if __name__ == "__main__":
    config_file = "/ceph/chpc/shared/janine_bijsterbosch_group/lucas_scratch/SiT_structural_encoder/config/hparams_SiTLN_recon.yml"
    with open(config_file) as f:
        config = yaml.safe_load(f)

    main(config)