import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.blocks.mlp import MLPBlock

class LoraLinear(nn.Module):
    def __init__(self, in_features, out_features, r=8):
        super().__init__()

        # Initialize LoRA matrices
        self.lora_matrix_B = nn.Parameter(torch.zeros(out_features, r))
        self.lora_matrix_A = nn.Parameter(torch.randn(r, in_features))
        
    def forward(self, x):
        # Compute LoRA weight adjustment
        lora_weights = torch.matmul(self.lora_matrix_B, self.lora_matrix_A)
        # Apply the original and LoRA-adjusted linear transformations
        return F.linear(x, lora_weights)


class SelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=12, dropout=0., qkv_proj_bias=False, lora=False):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size

        self.lora = lora
        
        # qkv projection
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_proj_bias)
        # projection
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.proj_drop = nn.Dropout(dropout)
        
        # lora
        if self.lora:
            self.lora_q, self.lora_k, self.lora_v = \
                LoraLinear(hidden_size, hidden_size, r=128), \
                LoraLinear(hidden_size, hidden_size, r=128), \
                LoraLinear(hidden_size, hidden_size, r=128)

        # dropout
        self.dropout = dropout

    def forward(self, x, attn_mask=None):
        # batch size, sequence length, embedding dimensionality (n_embd)
        B, N, C = x.shape
        
        # split heads
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        if self.lora:
            lora_q, lora_k, lora_v = \
                self.lora_q(x).reshape(B, self.num_heads, N, C // self.num_heads), \
                self.lora_k(x).reshape(B, self.num_heads, N, C // self.num_heads), \
                self.lora_v(x).reshape(B, self.num_heads, N, C // self.num_heads)
            q, k, v = q + lora_q, k + lora_k, v + lora_v
            
        # attention (scaled dot product)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, \
                dropout_p=self.dropout if self.training else 0, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, N, C) # re-assemble all head outputs side by side
        
        y = self.proj(y)
        y = self.proj_drop(y)
        return y
    
    
# class MemEffAttention(SelfAttention):
#     def __init__(self, hidden_size, num_heads=12, dropout=0., qkv_proj_bias=False, lora=False):
#         super().__init__(hidden_size, num_heads=12, dropout=0., qkv_proj_bias=False, lora=False)
#         #self.proj_drop = nn.Dropout(dropout)
    
#     def forward(self, x, attn_mask=None, attn_bias=None):
#         # if not XFORMERS_AVAILABLE:
#         #     if attn_bias is not None:
#         #         raise AssertionError("xFormers is required for using nested tensors")
#         #     return super().forward(x)

#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

#         q, k, v = unbind(qkv, 2)

#         if self.lora:
#             lora_q, lora_k, lora_v = self.lora_q(x).reshape(B, self.num_heads, N, C // self.num_heads), \
#                 self.lora_k(x).reshape(B, self.num_heads, N, C // self.num_heads), \
#                 self.lora_v(x).reshape(B, self.num_heads, N, C // self.num_heads)
#             q, k, v = q + lora_q, k + lora_k, v + lora_v

#         x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
#         x = x.reshape([B, N, C])

#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x
    

class AttentionBlock(nn.Module):
    """
    A transformer block with Attention
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        qkv_bias: bool = False,
        save_attn: bool = False,
        lora: bool = False,
        attn_layer: str='normal',
        norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        """
        Args:
            hidden_size (int): dimension of hidden layer.
            mlp_dim (int): dimension of feedforward layer.
            num_heads (int): number of attention heads.
            dropout_rate (float, optional): fraction of the input units to drop. Defaults to 0.0.
            qkv_bias (bool, optional): apply bias term for the qkv linear layer. Defaults to False.
            save_attn (bool, optional): to make accessible the attention matrix. Defaults to False.

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")

        self.dropout_rate = dropout_rate

        #self.mlp = SwiGLU(hidden_size, mlp_dim, multiple_of=256, ffn_dim_multiplier=4)
        
        self.mlp = MLPBlock(hidden_size, mlp_dim, dropout_rate)
        self.att_norm = norm_layer(hidden_size)
        self.ffn_norm = norm_layer(hidden_size)
        
        # self.dropout1 = nn.Dropout(dropout_rate)
        # self.dropout2 = nn.Dropout(dropout_rate)
        
        # self.drop_path1 = StochasticDepth(dropout_rate, mode="row")
        # self.drop_path2 = StochasticDepth(dropout_rate, mode="row")
        
        self.attn = SelfAttention(hidden_size, num_heads, dropout=dropout_rate, \
            qkv_proj_bias=qkv_bias, lora=lora)

    def forward(self, hidden_states, residual=None):
        hidden_states = hidden_states + self.attn(self.att_norm(hidden_states))
        hidden_states = hidden_states + self.mlp(self.ffn_norm(hidden_states))
        
        return hidden_states, residual
    