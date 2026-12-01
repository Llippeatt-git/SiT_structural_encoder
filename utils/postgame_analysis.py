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

import matplotlib.pyplot as plt
import seaborn as sns

from utils import calculate_correlation



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='run correlation, z-scoring, other performance metrics in brain space')
    parser.add_argument('--origin', type=str, required=True,
                        help='subject original brain')
    
    parser.add_argument('--recon', type=str, required=True,
                        help='subject reconstructed brain')
    args = parser.parse_args()
    origin_path = args.origin
    reconstructed_path = args.recon

    origin_data = list(nib.load(origin_path).agg_data())
    recon_data = list(nib.load(reconstructed_path).agg_data())

    ## correlation
    r = stats.pearsonr(origin_data, recon_data).statistic
    print(r)

    mae = np.nanmean(np.abs(origin_data - recon_data))
    print(mae)

    
