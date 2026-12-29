import sys
sys.path.append('../') #models
sys.path.append('./') # utils folders
sys.path.append('../../')

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange
from torch import Tensor
from typing import Optional
# from vit_pytorch.vit import Transformer #See here: https://github.com/lucidrains/vit-pytorch/blob/main/vit_pytorch/vit.py
# from utils import utils
# from models.models_helper_fcn import * # pretty sure this is for DDPM
# from timm.models.layers import DropPath, to_2tuple, trunc_normal_

# helper classes
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()

        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5 #square root of d_k and it is used as denominator hence **-0.5
        self.norm = nn.LayerNorm(dim) #layer norm instead of batch norm
        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, 
                 dim, 
                 depth, 
                 heads, 
                 dim_head, 
                 mlp_dim, 
                 dropout = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout),
                FeedForward(dim, mlp_dim, dropout = dropout)
            ])
            )

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)
    
# class PositionalEncoding(nn.Module):
#     def __init__(self, d_model: int, seq_len: int, dropout: float):
#         super().__init__()
#         self.d_model = d_model
#         self.seq_len = seq_len
#         self.dropout = nn.Dropout(dropout)
#         # Create a matrix of shape (seq_len, d_model)
#         pe = torch.zeros(seq_len, d_model)
#         # Create a vector of shape (seq_len)
#         position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1) # (seq_len, 1)
#         # Create a vector of shape (d_model)
#         div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)) # (d_model / 2)
#         # Apply sine to even indices
#         pe[:, 0::2] = torch.sin(position * div_term) # sin(position * (10000 ** (2i / d_model))
#         # Apply cosine to odd indices
#         pe[:, 1::2] = torch.cos(position * div_term) # cos(position * (10000 ** (2i / d_model))
#         # Add a batch dimension to the positional encoding
#         pe = pe.unsqueeze(0) # (1, seq_len, d_model)
#         # Register the positional encoding as a buffer
#         self.register_buffer('pe', pe)

#     def forward(self, x):
#         x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False) # (batch, seq_len, d_model)
#         return self.dropout(x)

class TransformerDecoderBlock(nn.Module):
    def __init__(self, 
                 input_dim, 
                 d_model, 
                 nhead, 
                 dim_feedforward, 
                 dropout=0.1):
        super(TransformerDecoderBlock, self).__init__()
        self.d_model = d_model
        
        self.masked_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None):
        # Masked Multi-Head Attention
        tgt2, masked_attn_weights = self.masked_multihead_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = tgt + self.dropout1(tgt2)  # Residual connection
        tgt = self.norm1(tgt)
        
        # Cross-Multi-Head Attention
        tgt2, cross_attn_weights = self.cross_multihead_attn(tgt, memory, memory)
        tgt = tgt + self.dropout2(tgt2)  # Residual connection
        tgt = self.norm2(tgt)
        
        # Feed Forward
        tgt2 = self.feed_forward(tgt)
        tgt = tgt + self.dropout3(tgt2)  # Residual connection
        tgt = self.norm3(tgt)
        
        return tgt, masked_attn_weights, cross_attn_weights
    


class PatchLinear(nn.Module):
    '''
    A separate linear layer for every patch: (B, P, in) -> (B, P, out). No information moves
    between patches. Weights are not shared because vertex order and orientation differ
    from patch to patch (patch PCA also has its own basis per patch).
    '''
    def __init__(self, num_patches, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_patches, in_features, out_features) * in_features ** -0.5)
        self.bias = nn.Parameter(torch.zeros(num_patches, out_features))

    def forward(self, x):
        return torch.einsum('b p i, p i o -> b p o', x, self.weight) + self.bias


class SurfaceImageTransformer_ICArecon(nn.Module):
    '''
    decoder = 'dense' (default): the original model. One linear layer connects all P*dim
        values to all output vertices (~3 billion weights at dim 192), which makes it easy to
        memorize the training subjects.
    decoder = 'patch': each patch's vertices are predicted from that patch's own token
        (~9.4 million weights at dim 192).
          bottleneck_k = k:    the latent is k numbers per patch, (B, P*k). They are expanded
              back to dim and pass through dec_depth transformer layers, so patches can
              still share context while decoding. Compare with patch PCA at the same k.
          bottleneck_k = None: no compression (latent is P*dim, larger than the input). A
              high correlation then only shows that the model can copy its input.
    '''
    def __init__(self, *,
                        dim=384, 
                        depth=6,
                        heads=4,
                        num_patches=320,
                        num_channels=1,
                        num_vertices=153,
                        dim_head=64,
                        dropout=0.1,
                        emb_dropout=0.3,
                        bottleneck_k=None,
                        decoder='dense',
                        dec_depth=4,
                        ):

        super().__init__()

        assert decoder in {'dense', 'patch'}, "decoder must be 'dense' or 'patch'"
        self.decoder_type = decoder
        self.bottleneck_k = bottleneck_k
        self.num_patches = num_patches

        patch_dim = num_channels * num_vertices
        mlp_dim = 4*dim

        # inputs has size = b * c * n * v
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c n v  -> b n (v c)'),
            nn.Linear(patch_dim, dim),          # no LayerNorm before this
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        ## output is in same form:
        # [B, P, D] --> [batch size, patch size, dim]
        
        if decoder == 'patch':
            if bottleneck_k is not None:
                self.squeeze = PatchLinear(num_patches, dim, bottleneck_k)      # -> latent
                self.unsqueeze = PatchLinear(num_patches, bottleneck_k, dim)
                self.dec_pos = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
                self.dec_transformer = Transformer(dim, dec_depth, heads, dim_head, mlp_dim, dropout)
            # the transformers end in a LayerNorm, so no extra norm is needed here
            self.patch_head = PatchLinear(num_patches, dim, patch_dim)
            self.patches_to_image = Rearrange('b n (v c) -> b c n v', c=num_channels)
            return

        ## bottleneck stuff, but should be abstract enough to work
        if bottleneck_k is not None:

            self.to_latent = nn.Sequential(
                nn.Linear(dim, bottleneck_k),
                Rearrange('b n d -> b (n d)'),
                nn.LayerNorm(num_patches * bottleneck_k),
                nn.Linear(num_patches * bottleneck_k, num_patches * dim),
            )
        else:
            self.to_latent = nn.Sequential(Rearrange('b n d  -> b (n d)')) # to have a latent vector
        # output in the form
        # [B, P*D]

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(num_patches*dim),
            nn.Linear(num_patches*dim, num_channels*num_patches*num_vertices)
        )

        # (B, C*P*V) -> (B, C, P, V). Same (v c) ordering as to_patch_embedding, so
        # channel/vertex values land back where they came from when num_channels > 1.
        self.to_image = Rearrange('b (n v c) -> b c n v',
                                  n=num_patches, v=num_vertices, c=num_channels)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, img):
        # (B, C, P, V) -> latent (B, P*D)
        x = self.to_patch_embedding(img) # (B, C, P, V) -> (B, P, D)

        x = x + self.pos_embedding
        x = self.dropout(x)

        x = self.transformer(x)

        if self.decoder_type == 'patch':
            if self.bottleneck_k is not None:
                x = self.squeeze(x)     # (B, P, D) -> (B, P, k)
            return x.flatten(1)         # (B, P*k), or (B, P*D) without a bottleneck

        return self.to_latent(x) # (B, P, D) -> (B, P*D)

    def decode(self, latent):
        if self.decoder_type == 'patch':
            x = latent.reshape(latent.shape[0], self.num_patches, -1)
            if self.bottleneck_k is not None:
                x = self.dec_transformer(self.unsqueeze(x) + self.dec_pos)
            return self.patches_to_image(self.patch_head(x))

        # latent (B, P*D) -> reconstruction (B, C, P, V), same shape as the input
        return self.to_image(self.mlp_head(latent))

    def forward(self, img):
        # returns only the reconstruction, shaped like img, so the training pipeline can
        # use model(inputs) directly; call encode() for the latent
        return self.decode(self.encode(img))
