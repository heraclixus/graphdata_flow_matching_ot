"""
Time embedding modules for flow matching.
"""
import torch
import torch.nn as nn
import math


class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding for flow time t ∈ [0, 1].
    
    Similar to positional embeddings in Transformers.
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        
        # MLP to process raw embeddings
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (B,) flow time values in [0, 1]
            
        Returns:
            emb: (B, embed_dim) time embeddings
        """
        device = t.device
        half_dim = self.embed_dim // 2
        
        # Frequency scaling
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb_scale)
        
        # Outer product: (B, 1) * (half_dim,) -> (B, half_dim)
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        
        # Sinusoidal encoding
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        # MLP refinement
        emb = self.mlp(emb)
        
        return emb
