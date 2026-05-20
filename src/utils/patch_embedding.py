# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# ...
# Modified to support padding-to-multiples and attention mask for padded tokens.

from __future__ import annotations
from collections.abc import Sequence
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.layers import Conv, trunc_normal_
from monai.utils import ensure_tuple_rep, optional_import
from monai.utils.module import look_up_option

from src.utils.pos_embed import build_sincos_position_embedding, interpolate_pos_embed_forward

Rearrange, _ = optional_import("einops.layers.torch", name="Rearrange")
SUPPORTED_EMBEDDING_TYPES = {"conv", "perceptron"}


class PatchEmbeddingBlock(nn.Module):
    """
    Patch embedding with padding support.
    Pads inputs up to ceil(img_size / patch_size) * patch_size, then applies Conv3d
    (kernel_size=stride=patch_size). Returns an attention mask for padded tokens if requested.
    """

    def __init__(
        self,
        in_channels: int,
        img_size: Sequence[int] | int,
        patch_size: Sequence[int] | int,
        hidden_size: int,
        num_heads: int,
        patch_embed: str = "conv",
        pos_embed: str = "learnable",  # {"none","learnable","sincos"}
        dropout_rate: float = 0.0,
        spatial_dims: int = 3,
        return_mask: bool = False,     # NEW: optionally return [B, N] bool mask (True = masked/padded token)
    ) -> None:
        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError(f"dropout_rate {dropout_rate} should be between 0 and 1.")
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden size {hidden_size} should be divisible by num_heads {num_heads}.")

        self.patch_embed = look_up_option(patch_embed, SUPPORTED_EMBEDDING_TYPES)
        img_size = ensure_tuple_rep(img_size, spatial_dims)
        patch_size = ensure_tuple_rep(patch_size, spatial_dims)

        self.img_size = img_size
        self.patch_size = patch_size
        self.spatial_dims = spatial_dims
        self.return_mask = return_mask

        # Basic sanity checks
        for m, p in zip(img_size, patch_size):
            if m < p:
                raise ValueError("patch_size should be smaller than or equal to img_size.")
            if self.patch_embed == "perceptron" and (m % p != 0):
                # perceptron expects exact divisibility
                raise ValueError("perceptron patch_embed requires img_size divisible by patch_size.")

        # --- Grid sizes ---
        # We will initialize positional embeddings on the *ceil* grid
        # (i.e., what you'd get *after padding*), and interpolate at runtime if needed.
        self.grid_size_init = tuple(int(math.ceil(m / p)) for m, p in zip(img_size, patch_size))
        self.n_patches = int(np.prod(self.grid_size_init))
        self.patch_dim = int(in_channels * np.prod(patch_size))

        # --- Patch embed layer ---
        if self.patch_embed == "conv":
            self.patch_embeddings: nn.Module = Conv[Conv.CONV, spatial_dims](
                in_channels=in_channels,
                out_channels=hidden_size,
                kernel_size=patch_size,
                stride=patch_size,
            )
        else:
            raise ValueError(f"patch_embed type {patch_embed} not supported with padding scenario.")

        # --- Positional embeddings ---
        self.position_embeddings = nn.Parameter(torch.zeros(1, self.n_patches, hidden_size))
        self.dropout = nn.Dropout(dropout_rate)

        if pos_embed == "none":
            self.position_embeddings = None
        elif pos_embed == "learnable":
            trunc_normal_(self.position_embeddings, mean=0.0, std=0.02, a=-2.0, b=2.0)
        elif pos_embed == "sincos":
            with torch.no_grad():
                pos_embed = build_sincos_position_embedding(self.grid_size_init, hidden_size, spatial_dims)
                self.position_embeddings.data.copy_(pos_embed.float())
        else:
            raise ValueError(f"pos_embed type {pos_embed} not supported.")

        self.pos_embed_type = pos_embed  # keep for forward
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, mean=0.0, std=0.02, a=-2.0, b=2.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @staticmethod
    def _pad_to_multiples(x: torch.Tensor, patch_size: Sequence[int]):
        """
        Pads x (B,C,D,H,W) at the END of each spatial dim to reach the next multiple of patch_size.
        Returns: x_pad, (D_pad, H_pad, W_pad)
        """
        B, C, D, H, W = x.shape
        pD, pH, pW = patch_size
        D_pad = (-(D % pD)) % pD
        H_pad = (-(H % pH)) % pH
        W_pad = (-(W % pW)) % pW
        if D_pad or H_pad or W_pad:
            # F.pad expects (W_left, W_right, H_left, H_right, D_left, D_right)
            x = F.pad(x, (0, W_pad, 0, H_pad, 0, D_pad))
        return x, (D_pad, H_pad, W_pad)

    def _make_padding_mask_tokens(
        self, x_shape_before_pad: Sequence[int], pads: Sequence[int]
    ) -> torch.Tensor:
        """
        Build a token-level mask [1,B,N] where True indicates a token overlaps padded voxels.
        We create a voxel mask (1 for real voxels, 0 for padded), pad it the same way,
        then downsample with avg_pool3d using kernel=stride=patch_size to the token grid.
        """
        _, _, D, H, W = x_shape_before_pad
        D_pad, H_pad, W_pad = pads
        device = "cpu"  # will move to x.device in forward

        voxel_mask = torch.ones((1, 1, D, H, W), device=device, dtype=torch.float32)
        if D_pad or H_pad or W_pad:
            voxel_mask = F.pad(voxel_mask, (0, W_pad, 0, H_pad, 0, D_pad))  # zeros in padded area

        # Downsample to tokens: any token with avg < 1 touches padded area
        kernel = self.patch_size
        stride = self.patch_size
        token_mask = F.avg_pool3d(voxel_mask, kernel_size=kernel, stride=stride)  # [1,1,D',H',W']
        token_mask = (token_mask < 1.0)  # True where padded overlaps exist
        token_mask = token_mask.flatten(2)  # [1,1,N]
        return token_mask  # keep [1,1,N] for easy expand

    def forward(self, x, *, return_mask: bool | None = None):
        """
        Args:
            x: [B, C, D, H, W]
            return_mask: override constructor flag (True => also return attention mask [B, N] bool)
        Returns:
            embeddings: [B, N, hidden]
            (optional) attn_mask: [B, N] bool  (True = mask out padded tokens)
        """
        if return_mask is None:
            return_mask = self.return_mask

        B, C, D, H, W = x.shape
        x_device = x.device

        # 1) Pad to multiples of patch_size
        x, pads = self._pad_to_multiples(x, self.patch_size)
        _, _, Dp, Hp, Wp = x.shape  # padded sizes
        grid_now = (Dp // self.patch_size[0], Hp // self.patch_size[1], Wp // self.patch_size[2])
        N_now = int(np.prod(grid_now))

        # 2) Positional embeddings (interpolate to current token grid if needed)
        if self.position_embeddings is not None:
            if (Dp, Hp, Wp) != tuple(self.img_size):
                #print(f"PatchEmbeddingBlock: input size {(D,H,W)} padded to {(Dp,Hp,Wp)}, grid {grid_now}, interpolating pos_embed")
                # interpolate_pos_embed_forward expects the original img_size and current x
                position_embeddings = interpolate_pos_embed_forward(
                    x,
                    orig_size=self.img_size,
                    position_embeddings=self.position_embeddings,
                    patch_size=self.patch_size,
                    spatial_dims=self.spatial_dims,
                )  # [1, N_now, hidden]
            else:
                # may still mismatch if img_size wasn't divisible; handle by reshaping to init grid and interpolate
                if N_now != self.position_embeddings.shape[1]:
                    position_embeddings = interpolate_pos_embed_forward(
                        x,
                        orig_size=self.img_size,
                        position_embeddings=self.position_embeddings,
                        patch_size=self.patch_size,
                        spatial_dims=self.spatial_dims,
                    )
                else:
                    position_embeddings = self.position_embeddings
        else:
            position_embeddings = None

        # 3) Tokenize
        x = self.patch_embeddings(x)                  # [B, hidden, D', H', W']
        x = x.flatten(2).transpose(-1, -2)            # [B, N', hidden]
        # Sanity align: in case conv produced a slightly different N (shouldn't if padded as above)
        if x.shape[1] != N_now:
            N_now = x.shape[1]

        # 4) Add positional encodings
        if position_embeddings is not None:
            #print("PatchEmbeddingBlock: position_embeddings shape", position_embeddings.shape)
            if position_embeddings.shape[1] != N_now:
                # Last-resort safety: interpolate again based on x if shape drifted
                position_embeddings = interpolate_pos_embed_forward(
                    x.transpose(-1, -2).reshape(B, x.shape[-1], *grid_now),  # fake [B,C,D',H',W']
                    orig_size=self.img_size,
                    position_embeddings=self.position_embeddings,
                    patch_size=self.patch_size,
                    spatial_dims=self.spatial_dims,
                )
            embeddings = x + position_embeddings.to(x.device)
        else:
            embeddings = x

        embeddings = self.dropout(embeddings)

        if not return_mask:
            return embeddings

        # 5) Build attention mask for padded tokens (True = should be masked)
        token_mask_1x1N = self._make_padding_mask_tokens((B, C, D, H, W), pads).to(x_device)  # [1,1,N]
        if token_mask_1x1N.shape[-1] != embeddings.shape[1]:
            # Recompute directly from padded shapes if mismatch
            voxel_mask = torch.ones((1, 1, D, H, W), device=x_device, dtype=torch.float32)
            voxel_mask = F.pad(voxel_mask, (0, pads[2], 0, pads[1], 0, pads[0]))
            token_mask_1x1N = (F.avg_pool3d(voxel_mask, kernel_size=self.patch_size, stride=self.patch_size) < 1.0)
            token_mask_1x1N = token_mask_1x1N.flatten(2)

        attn_mask = token_mask_1x1N.expand(B, -1, -1).reshape(B, -1)  # [B, N]
        return embeddings, attn_mask