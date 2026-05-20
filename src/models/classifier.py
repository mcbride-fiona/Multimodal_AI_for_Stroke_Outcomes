import torch
import torch.nn as nn

class MultiModalLateFusion(nn.Module):
    def __init__(
        self,
        dim,  # Image feature dimension (e.g., 768 for ViT) - can be 0 if no images
        num_classes=2,
        tabular_dim=0,  # TabPFN embedding dimension (0 if not used)
        text_dim=0,  # Text embedding dimension (0 if not used)
        dropout=0.1,
        hidden_dim=512,  # Project all modalities to this size for balanced fusion
        use_coral=False,  # Enable CORAL ordinal regression
        use_cross_attn=False,  # Self-attention over modality tokens before MLP fusion
        num_attn_heads=8,  # Number of attention heads (hidden_dim must be divisible by this)
    ):
        super().__init__()
        
        # Track which modalities are being used
        self.use_image = dim > 0
        self.use_tabular = tabular_dim > 0
        self.use_text = text_dim > 0
        self.use_coral = use_coral
        self.use_cross_attn = use_cross_attn
        
        # Validate at least one modality is enabled
        if not (self.use_image or self.use_tabular or self.use_text):
            raise ValueError("Must use at least one modality! All dims are 0.")
        
        # ================================================================
        # MODALITY-SPECIFIC PROJECTIONS - Balance dimensions before fusion
        # ================================================================
        
        if self.use_image:
            self.image_projection = nn.Sequential(
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        
        if self.use_tabular:
            self.tabular_projection = nn.Sequential(
                nn.Linear(tabular_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        
        if self.use_text:
            # Project large text features down to hidden_dim
            self.text_projection = nn.Sequential(
                nn.Linear(text_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        
        # Calculate fusion dimension (all modalities now have same size!)
        num_modalities = sum([self.use_image, self.use_tabular, self.use_text])
        fusion_dim = hidden_dim * num_modalities

        # ================================================================
        # MODALITY-LEVEL SELF-ATTENTION (optional)
        # Each modality token attends to all others before concatenation.
        # Only active when num_modalities > 1.
        # ================================================================
        if use_cross_attn:
            self.modality_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_attn_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.modality_attn_norm = nn.LayerNorm(hidden_dim)

        # ================================================================
        # FUSION LAYERS - Process balanced multimodal features
        # ================================================================
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.LayerNorm(fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # ================================================================
        # CLASSIFICATION HEAD - CORAL or Standard
        # ================================================================
        if use_coral:
            # CORAL: K-1 threshold outputs for K classes
            output_dim = num_classes - 1
            print(f"Using CORAL ordinal regression: {num_classes} classes → {output_dim} thresholds")
        else:
            # Standard: K class outputs
            output_dim = num_classes
            print(f"Using standard classification: {num_classes} classes")
        
        self.classifier = nn.Linear(hidden_dim, output_dim)
        
        print(f"MultiModalLateFusion initialized:")
        print(f"  Image dim: {dim} → {hidden_dim if self.use_image else 0} (enabled: {self.use_image})")
        print(f"  Tabular dim: {tabular_dim} → {hidden_dim if self.use_tabular else 0} (enabled: {self.use_tabular})")
        print(f"  Text dim: {text_dim} → {hidden_dim if self.use_text else 0} (enabled: {self.use_text})")
        print(f"  Modality-level self-attention: {use_cross_attn}" + (f" ({num_attn_heads} heads)" if use_cross_attn else ""))
        print(f"  Fusion dim: {fusion_dim} ({num_modalities} modalities × {hidden_dim})")
        print(f"  Output dim: {output_dim} ({'CORAL thresholds' if use_coral else 'classes'})")
    
    
    def forward(self, img_features=None, tabular_features=None, text_features=None):
        """
        Args:
            img_features: [B, dim] - ViT CLS token (optional if not using images)
            tabular_features: [B, tabular_dim] - TabPFN embeddings (optional)
            text_features: [B, text_dim] - Llama embeddings (optional)
        
        Returns:
            logits: [B, K-1] if CORAL, [B, K] if standard
        """
        projected_features = []
        
        # Project each modality to same dimension
        if self.use_image:
            if img_features is None:
                raise ValueError("Image features are required but not provided!")
            projected_features.append(self.image_projection(img_features))
        
        if self.use_tabular:
            if tabular_features is None:
                raise ValueError("Tabular features are required but not provided!")
            projected_features.append(self.tabular_projection(tabular_features))
        
        if self.use_text:
            if text_features is None:
                raise ValueError("Text features are required but not provided!")
            projected_features.append(self.text_projection(text_features))
        
        # Optional: self-attention across modality tokens before fusion
        if self.use_cross_attn and len(projected_features) > 1:
            # [B, N_mod, hidden_dim]
            x = torch.stack(projected_features, dim=1)
            attn_out, _ = self.modality_attn(x, x, x)
            x = self.modality_attn_norm(x + attn_out)
            # Flatten back to [B, N_mod * hidden_dim]
            combined = x.flatten(1)
        else:
            combined = torch.cat(projected_features, dim=-1)

        # Fusion
        fused = self.fusion(combined)
        
        # Classification
        logits = self.classifier(fused)

        return logits


class IntermediateFusionClassifier(nn.Module):
    """
    Classifier for ViT intermediate fusion (layer-6 token injection).

    Tabular and text embeddings are projected to ViT token space and injected
    into the ViT at a mid-layer so that image attention can condition on clinical
    data during processing. This class handles:
      1. project_cross_modal_tokens(): map tabular/text → [B, N, hidden_size] tokens
         (called before the ViT forward pass)
      2. forward(): apply classification head to ViT CLS token output
         (tabular/text kwargs accepted but ignored — already consumed by the ViT)
    """

    def __init__(
        self,
        hidden_size=768,
        num_classes=2,
        tabular_dim=0,
        text_dim=0,
        dropout=0.1,
        use_tabular=False,
        use_text=False,
    ):
        super().__init__()
        self.use_tabular = use_tabular and tabular_dim > 0
        self.use_text = use_text and text_dim > 0

        if self.use_tabular:
            self.tabular_proj = nn.Sequential(
                nn.Linear(tabular_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.tabular_type_embed = nn.Parameter(torch.zeros(1, 1, hidden_size))

        if self.use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.text_type_embed = nn.Parameter(torch.zeros(1, 1, hidden_size))

        # Classification head: CLS token → logits
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_classes),
        )

        print(f"IntermediateFusionClassifier initialized:")
        print(f"  hidden_size={hidden_size}, num_classes={num_classes}")
        print(f"  Tabular injection: {self.use_tabular} (dim={tabular_dim})")
        print(f"  Text injection:    {self.use_text} (dim={text_dim})")

    def project_cross_modal_tokens(self, tabular_features=None, text_features=None):
        """
        Project tabular/text embeddings to [B, N_tokens, hidden_size] for ViT injection.

        Returns None if no modalities are active.
        """
        tokens = []
        if self.use_tabular and tabular_features is not None:
            tok = self.tabular_proj(tabular_features).unsqueeze(1)  # [B, 1, hidden_size]
            tok = tok + self.tabular_type_embed
            tokens.append(tok)
        if self.use_text and text_features is not None:
            tok = self.text_proj(text_features).unsqueeze(1)  # [B, 1, hidden_size]
            tok = tok + self.text_type_embed
            tokens.append(tok)
        if not tokens:
            return None
        return torch.cat(tokens, dim=1)  # [B, 1-or-2, hidden_size]

    def forward(self, img_features=None, tabular_features=None, text_features=None):
        """
        Args:
            img_features: [B, hidden_size] — CLS token from ViT after intermediate fusion
            tabular_features: ignored (already injected into ViT via project_cross_modal_tokens)
            text_features:    ignored (already injected into ViT via project_cross_modal_tokens)
        """
        return self.head(img_features)