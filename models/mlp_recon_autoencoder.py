'''
Baseline autoencoder used to test whether demeaned HCP-YA surface data is learnable at all.

Architecture (exactly as in the collapse test):
    [B, C, N, V] --flatten--> Linear(C*N*V -> latent_dim) --> latent [B, latent_dim]
    latent --> Linear(latent_dim -> C*N*V) --reshape--> [B, C, N, V]

There is no activation between the layers, so this is a LINEAR autoencoder: at its optimum
it spans the same subspace as PCA with latent_dim components. It is a reference point, not a
replacement for SiT. If it reconstructs individual structure and SiT does not, the problem is
in the SiT architecture, not the data, loss, or optimiser.

It has the same interface as models.sit_recon_encoder.SiT (encode / decode / forward on
[B, C, N, V]), so it can be dropped into tools/recon_pipeline.py.
'''

import torch
from torch import nn


class MLPAutoencoder(nn.Module):
    def __init__(self, *,
                 latent_dim,
                 num_patches=320,
                 num_vertices=153,
                 num_channels=1):
        super().__init__()
        self.input_shape = (num_channels, num_patches, num_vertices)
        input_dim = num_channels * num_patches * num_vertices

        self.encoder = nn.Sequential(
            nn.Flatten(),                          # [B, C, N, V] -> [B, C*N*V]
            nn.Linear(input_dim, latent_dim),
        )
        self.decoder = nn.Linear(latent_dim, input_dim)

    def encode(self, img):
        return self.encoder(img)                   # [B, latent_dim]

    def decode(self, latent_x):
        out = self.decoder(latent_x)               # [B, C*N*V]
        return out.view(out.shape[0], *self.input_shape)

    def forward(self, x):
        return self.decode(self.encode(x))
