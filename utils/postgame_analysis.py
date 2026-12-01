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





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='run correlation, z-scoring, other stats. metrics in brain space')
    parser.add_argument('--origin', type=str, required=True,
                        help='subject original brain')
    
    parser.add_argument('--recon', type=str, required=True,
                        help='subject reconstructed brain')
    args = parser.parse_args()
    original = args.origin
    reconstructed = args.recon

    print(original)
    print("****************************************")
    print(reconstructed)