import torch
import torch.nn as nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(
        self,
        embedding_dim,
        projection_dim,
        output_dim,
        dropout,
    ):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        #self.layer_norm = nn.LayerNorm(output_dim)
    
    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        #x = self.layer_norm(x)
        return x
    

class FeatureAdapter(nn.Module):
    """
    Adapts features [B, D] to sequence format for cross-attention.
    
    Strategy 1: Learnable query tokens (like CLIP/BLIP)
    """
    def __init__(self, input_dim, output_dim, num_tokens=1):
        super().__init__()
        self.num_tokens = num_tokens
        
        # Learnable query tokens
        self.query_tokens = nn.Parameter(torch.randn(1, num_tokens, output_dim))
        
    def forward(self, features):
        """
        Args:
            features: (B, D_in) - flat CNN features
        Returns:
            output: (B, num_tokens, D_out) - sequence features
        """
        B = features.shape[0]
        
        # Expand to sequence: add as key/value for attention
        # Return both query tokens and projected features
        queries = self.query_tokens.expand(B, -1, -1)  # (B, num_tokens, D_out)
        keys_values = features.unsqueeze(1)  # (B, 1, D_out)
        
        return queries, keys_values
    

class CrossAttention(nn.Module):
    """
    Cross-attention module for attending from one modality to another.
    Query comes from one modality, Key and Value from another.
    """
    def __init__(self, dim, num_heads=8, qkv_bias=False, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Separate projections for Q, K, V
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.out_proj = nn.Linear(dim, dim)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        
    def forward(self, query, key_value, mask=None):
        """
        Args:
            query: (B, N_q, D) - features from query modality
            key_value: (B, N_kv, D) - features from key/value modality
            mask: (B, N_q, N_kv) - attention mask (optional)
        Returns:
            output: (B, N_q, D) - attended features
        """
        B, N_q, D = query.shape
        N_kv = key_value.shape[1]
        
        # Project to Q, K, V
        q = self.q_proj(query).reshape(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores: (B, num_heads, N_q, N_kv)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1) == 0, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N_q, D)
        x = self.out_proj(x)
        x = self.proj_dropout(x)
        
        return x

class MultiModalLateFusion(nn.Module):
    """
    Late fusion classifier supporting image, tabular, and text modalities.
    """
    def __init__(
        self,
        dim,  # Image feature dimension (e.g., 768 for ViT)
        num_classes=2,
        tabular_dim=512,  # TabPFN embedding dimension
        text_dim=0,  # Text embedding dimension (0 if not used)
        use_text=False,
        dropout=0.1,
    ):
        super().__init__()
        
        self.use_text = use_text
        
        # Calculate total fusion dimension
        fusion_dim = dim + tabular_dim
        if use_text and text_dim > 0:
            fusion_dim += text_dim

        print(f"MultiModalLateFusion initialized:")
        print(f"  Image dim: {dim}")
        print(f"  Tabular dim: {tabular_dim}")
        print(f"  Text dim: {text_dim if use_text else 'Not used'}")
        print(f"  Fusion dim: {fusion_dim}")
        print(f"  Output classes: {num_classes}")
        
        # Fusion layers
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, fusion_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Classification head
        self.classifier = nn.Linear(fusion_dim // 4, num_classes)
    
    
    def forward(self, img_features, tabular_features=None, text_features=None):
        """
        Args:
            img_features: [B, dim] - ViT CLS token
            tabular_features: [B, tabular_dim] - TabPFN embeddings
            text_features: [B, text_dim] - Llama embeddings (optional)
        
        Returns:
            logits: [B, num_classes]
        """
        features = [img_features]
        
        if tabular_features is not None:
            features.append(tabular_features)
        
        if self.use_text and text_features is not None:
            features.append(text_features)
        
        # Concatenate all modalities
        combined = torch.cat(features, dim=-1)
        
        # Fusion
        fused = self.fusion(combined)
        
        # Classification
        logits = self.classifier(fused)
        
        return logits
        
    
#class MultiModalLateFusion(nn.Module):
    #"""
    #Late fusion using bidirectional cross-attention between modalities.
    #Each modality attends to the other, then features are combined.
    #"""
    #def __init__(self, dim, num_heads=8, num_tokens=32, num_classes=2, fusion_type='gate'):
        #super().__init__()
        #self.fusion_type = fusion_type
        
        # Feature adapters for each modality
        #self.feature_adapter = FeatureAdapter(dim, dim, num_tokens=num_tokens)
        #self.feature_cross_attn = CrossAttention(dim, num_heads)
        # Cross-attention: modality1 -> modality2
        #self.cross_attn_1to2 = CrossAttention(dim, num_heads)
        # Cross-attention: modality2 -> modality1
        #self.cross_attn_2to1 = CrossAttention(dim, num_heads)
        
        # Layer normalization
        #self.norm1 = nn.LayerNorm(dim)
        #self.norm2 = nn.LayerNorm(dim)
        
        # Fusion layer
        #if fusion_type == 'concat':
            #self.fusion = nn.Linear(dim * 2, dim)
        #elif fusion_type == 'add':
            #self.fusion = None
        #elif fusion_type == 'gate':
            #self.gate = nn.Sequential(
                #nn.Linear(dim * 2, dim),
                #nn.ReLU(),
                #nn.Linear(dim, dim),
                #nn.Tanh()
            #)
            
        #self.proj1 = ProjectionHead(
            #embedding_dim=768,
            #projection_dim=dim,
            #output_dim=dim,
            #dropout=0.1,
        #)
        #self.proj2 = ProjectionHead(
            #embedding_dim=192,
            #projection_dim=dim,
            #output_dim=dim,
            #dropout=0.1,
        #)
        
        #self.classifier = nn.Linear(dim, num_classes)
        
    def forward(self, feat1, feat2):
        """
        Args:
            feat1: (B, N1, D) - features from modality 1 (e.g., vision)
            feat2: (B, N2, D) - features from modality 2 (e.g., tabular)
        Returns:
            fused: (B, N, D) - fused features
        """
        feat1, feat2 = self.proj1(feat1), self.proj2(feat2)
        
        feat2_query, feat2_kv = self.feature_adapter(feat2)  # Adapt modality 2 features
        feat2 = self.feature_cross_attn(feat2_query, feat2_kv)  # Refine modality 2 features
        
        # Modality 1 attends to modality 2
        feat1_attended = self.cross_attn_1to2(feat1, feat2)
        feat1_out = self.norm1(feat1 + feat1_attended)
        
        # Modality 2 attends to modality 1
        feat2_attended = self.cross_attn_2to1(feat2, feat1)
        feat2_out = self.norm2(feat2 + feat2_attended)  # Residual connection
        
        # Pool to get single representation per modality (mean pooling)
        feat1_pooled = feat1_out.mean(dim=1)  # (B, D)
        feat2_pooled = feat2_out.mean(dim=1)  # (B, D)
        
        # Fuse modalities
        if self.fusion_type == 'concat':
            fused = torch.cat([feat1_pooled, feat2_pooled], dim=-1)
            fused = self.fusion(fused)
        elif self.fusion_type == 'add':
            fused = feat1_pooled + feat2_pooled
        elif self.fusion_type == 'gate':
            gate = self.gate(torch.cat([feat1_pooled, feat2_pooled], dim=-1))
            fused = gate * feat1_pooled + (1 - gate) * feat2_pooled
        
        out = self.classifier(fused)
        
        return out