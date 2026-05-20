import collections
from typing import Optional

import torch
import torch.nn as nn

from timm.models.layers import to_2tuple, to_3tuple


import math
from typing import Optional, Sequence
import torch
import torch.nn as nn

from monai.utils import ensure_tuple_rep


def build_sincos_position_embedding(
    grid_size: Optional[Sequence[int]],
    embed_dim: int,
    spatial_dims: int = 3,
    temperature: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.nn.Parameter:
    """
    Build a fixed (non-trainable) sin-cos positional embedding for a token grid.
    Pass grid_size as the *token grid* after padding, e.g., grid_size = (ceil(D/pD), ceil(H/pH), ceil(W/pW)).

    Args:
        grid_size: Sequence[int] of length `spatial_dims`. For 3D use (D', H', W'). For 2D use (H', W').
        embed_dim: Total embedding dimension. Must be divisible by 2*spatial_dims.
        spatial_dims: 2 or 3.
        temperature: Base temperature used in the frequency spectrum.
        device, dtype: Optional device/dtype for the returned tensor.

    Returns:
        nn.Parameter of shape [1, N, embed_dim], requires_grad=False.
    """
    assert spatial_dims in (2, 3), f"spatial_dims must be 2 or 3, got {spatial_dims}"
    grid_size = ensure_tuple_rep(grid_size, spatial_dims)

    # Each axis gets (sin, cos) with pos_dim channels → embed_dim = (2 * spatial_dims) * pos_dim
    assert embed_dim % (2 * spatial_dims) == 0, \
        f"embed_dim={embed_dim} must be divisible by {2 * spatial_dims}"
    pos_dim = embed_dim // (2 * spatial_dims)

    # Frequency spectrum
    omega = torch.arange(pos_dim, dtype=torch.float32, device=device) / pos_dim
    omega = 1.0 / (temperature ** omega)  # [pos_dim]

    if spatial_dims == 2:
        H, W = grid_size  # token grid (H', W')
        yy = torch.arange(H, dtype=torch.float32, device=device)
        xx = torch.arange(W, dtype=torch.float32, device=device)
        # (H, W) mesh with ij indexing preserves axis order
        yy, xx = torch.meshgrid(yy, xx, indexing="ij")  # [H, W]

        # Flatten to [N], then outer-product with omega → [N, pos_dim]
        out_y = torch.einsum("n,d->nd", yy.reshape(-1), omega)
        out_x = torch.einsum("n,d->nd", xx.reshape(-1), omega)

        # Concatenate sin/cos per axis, order: (H,Y) then (W,X)
        pos_emb = torch.cat([torch.sin(out_y), torch.cos(out_y),
                             torch.sin(out_x), torch.cos(out_x)], dim=1)  # [N, 4*pos_dim]
        pos_emb = pos_emb.unsqueeze(0)  # [1, N, C]

    else:  # spatial_dims == 3
        D, H, W = grid_size  # token grid (D', H', W')
        zz = torch.arange(D, dtype=torch.float32, device=device)
        yy = torch.arange(H, dtype=torch.float32, device=device)
        xx = torch.arange(W, dtype=torch.float32, device=device)
        # (D, H, W) mesh, ij indexing → (z,y,x) order
        zz, yy, xx = torch.meshgrid(zz, yy, xx, indexing="ij")  # [D, H, W]

        out_z = torch.einsum("n,d->nd", zz.reshape(-1), omega)
        out_y = torch.einsum("n,d->nd", yy.reshape(-1), omega)
        out_x = torch.einsum("n,d->nd", xx.reshape(-1), omega)

        # Concatenate sin/cos per axis, order: (Z/D), (Y/H), (X/W)
        pos_emb = torch.cat([torch.sin(out_z), torch.cos(out_z),
                             torch.sin(out_y), torch.cos(out_y),
                             torch.sin(out_x), torch.cos(out_x)], dim=1)  # [N, 6*pos_dim]
        pos_emb = pos_emb.unsqueeze(0)  # [1, N, C]

    if dtype is not None:
        pos_emb = pos_emb.to(dtype)
    pos_param = nn.Parameter(pos_emb, requires_grad=False)
    return pos_param


def nth_root(N,k):
    """Return greatest integer x such that x**k <= N"""
    """https://stackoverflow.com/questions/15978781/how-to-find-integer-nth-roots"""
    x = int(N**(1/k))      
    while (x+1)**k <= N:
        x += 1
    while x**k > N:
        x -= 1
    return x

# --------------------------------------------------------
# Interpolate position embeddings for dynamic-resolution from checkpoint
# Modified from References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
def interpolate_pos_embed(
    model: torch.nn.Module, 
    checkpoint_model: collections.OrderedDict, 
    spatial_dims: int = 3,
) -> None:
    """
    Interpolates the position embedding in the given model checkpoint.

    :param model: The model to interpolate the position embedding in.
    :type model: torch.nn.Module
    :param checkpoint_model: The checkpoint model containing the position embedding.
    :type checkpoint_model: collections.OrderedDict
    :param spatial_dims: The number of spatial dimensions. Defaults to 3.
    :type spatial_dims: int
    :returns: None
    """
    
    if 'patch_embedding.position_embeddings' in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model['patch_embedding.position_embeddings']
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embedding.n_patches
        num_extra_tokens = model.patch_embedding.position_embeddings.shape[-2] - num_patches
        # height (== width) for the checkpoint position embedding
        if spatial_dims == 2 or spatial_dims == 3:
            orig_size = int(nth_root(pos_embed_checkpoint.shape[-2] - num_extra_tokens, spatial_dims))
        else:
            raise NotImplementedError(f"Spatial Dimension Size {spatial_dims} Not Implemented!")
            
        # height (== width) for the new position embedding
        new_size = int(nth_root(num_patches, spatial_dims))

        # class_token and dist_token are kept unchanged
        if orig_size != new_size:
            print("Position interpolate from origin size %d to new size %d" % (orig_size, new_size))
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            if spatial_dims == 2:
                pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
                pos_tokens = torch.nn.functional.interpolate(
                    pos_tokens, size=(new_size, new_size), mode='bicubic', align_corners=False)
                pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            elif spatial_dims == 3:
                pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, orig_size, embedding_size).permute(0, 4, 1, 2, 3)
                pos_tokens = torch.nn.functional.interpolate(
                    pos_tokens, size=(new_size, new_size, new_size), mode='trilinear', align_corners=False)
                pos_tokens = pos_tokens.permute(0, 2, 3, 4, 1).flatten(1, 3)
            else:
                raise NotImplementedError(f"Spatial Dimension Size {spatial_dims} Not Implemented!")
            
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            checkpoint_model['patch_embedding.position_embeddings'] = new_pos_embed
            
# --------------------------------------------------------
# Interpolate position embeddings for dynamic-resolution from model forward
# Modified from References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b

def interpolate_pos_embed_forward(
    x: torch.Tensor,
    orig_size: Sequence[int],
    position_embeddings: torch.Tensor,  # [1, N_orig(+extra), C]
    patch_size: Sequence[int],
    spatial_dims: int = 3,
) -> torch.Tensor:
    """
    Interpolate positional embeddings to match the token grid induced by `x`.
    Supports non-square/non-cubic grids (e.g., 3x19x19) from pad-to-multiples.

    Args:
        x: input volume [B, C, D, H, W] (3D) or [B, C, H, W] (2D).
        orig_size: original (pre-pad) spatial size, e.g., (D,H,W) or (H,W).
        position_embeddings: [1, N_total, C], where N_total = N_orig_tokens + num_extra_tokens.
        patch_size: patch size tuple.
        spatial_dims: 2 or 3.

    Returns:
        Interpolated position embeddings tensor [1, N_now_total, C]
        (same device/dtype as input `position_embeddings`).
    """
    assert spatial_dims in (2, 3), f"spatial_dims must be 2 or 3, got {spatial_dims}"
    device = position_embeddings.device
    dtype = position_embeddings.dtype

    # --- figure out counts/grids ---
    # orig grid (what PE was built for): ceil division to match pad-to-multiples
    if spatial_dims == 2:
        H0, W0 = orig_size
        pH, pW = patch_size
        g0 = ( _ceil_div(H0, pH), _ceil_div(W0, pW) )           # (H0', W0')
        Dims0 = g0[0] * g0[1]
        # current grid from x (ceil for safety)
        Hn, Wn = x.shape[-2], x.shape[-1]
        gn = ( _ceil_div(Hn, pH), _ceil_div(Wn, pW) )           # (Hn', Wn')
        DimsN = gn[0] * gn[1]
    else:
        D0, H0, W0 = orig_size
        pD, pH, pW = patch_size
        g0 = ( _ceil_div(D0, pD), _ceil_div(H0, pH), _ceil_div(W0, pW) )  # (D0', H0', W0')
        Dims0 = g0[0] * g0[1] * g0[2]
        # current grid from x (ceil for safety)
        Dn, Hn, Wn = x.shape[-3], x.shape[-2], x.shape[-1]
        gn = ( _ceil_div(Dn, pD), _ceil_div(Hn, pH), _ceil_div(Wn, pW) )  # (Dn', Hn', Wn')
        DimsN = gn[0] * gn[1] * gn[2]

    # number of extra (non-spatial) tokens in the PE
    N_total, C = position_embeddings.shape[-2], position_embeddings.shape[-1]
    # Try to infer num_extra_tokens robustly
    num_extra_tokens = N_total - Dims0
    if num_extra_tokens < 0:
        # If your checkpoint built PE on a different grid than ceil(orig/patch), fall back to no extra tokens
        num_extra_tokens = 0

    extra = position_embeddings[:, :num_extra_tokens].to(device=device, dtype=dtype)
    pos  = position_embeddings[:, num_extra_tokens:]  # spatial tokens only
    # Sanity: if mismatch, best-effort continue (reshape will raise if inconsistent)
    # reshape → channel-first field
    if spatial_dims == 2:
        H0p, W0p = g0
        pos = pos.reshape(1, H0p, W0p, C).permute(0, 3, 1, 2)   # [1, C, H0', W0']
        if (H0p, W0p) != (gn[0], gn[1]):
            pos = F.interpolate(pos, size=(gn[0], gn[1]), mode="bilinear", align_corners=False)
        pos = pos.permute(0, 2, 3, 1).reshape(1, DimsN, C)      # [1, N_now, C]
    else:
        D0p, H0p, W0p = g0
        pos = pos.reshape(1, D0p, H0p, W0p, C).permute(0, 4, 1, 2, 3)  # [1, C, D0', H0', W0']
        if (D0p, H0p, W0p) != (gn[0], gn[1], gn[2]):
            pos = F.interpolate(pos, size=(gn[0], gn[1], gn[2]), mode="trilinear", align_corners=False)
        pos = pos.permute(0, 2, 3, 4, 1).reshape(1, DimsN, C)         # [1, N_now, C]

    new_pos = torch.cat([extra, pos], dim=1).to(device=device, dtype=dtype)  # [1, num_extra + N_now, C]
    return new_pos