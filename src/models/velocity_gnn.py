"""
Conditional Velocity Field using Graph Neural Networks.

This implements v_θ(x_t, t; G, x_cond) for conditional flow matching.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .time_embedding import SinusoidalTimeEmbedding


class GraphConvLayer(nn.Module):
    """
    Simple graph convolution layer.
    
    h' = σ(D^{-1/2} A D^{-1/2} h W + b)
    
    Uses pre-computed normalized adjacency for efficiency.
    """
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)
        self.norm = nn.LayerNorm(out_dim)
    
    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) node features
            adj_norm: (N, N) normalized adjacency matrix
            
        Returns:
            out: (B, N, D') output features
        """
        # Graph convolution: A_norm @ X @ W
        # x: (B, N, D), adj_norm: (N, N)
        out = torch.matmul(adj_norm, x)  # (B, N, D)
        out = self.linear(out)  # (B, N, D')
        out = self.norm(out)
        return out


class TemporalConvBlock(nn.Module):
    """
    1D convolution over temporal dimension.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, D) temporal graph signal
            
        Returns:
            out: (B, T, N, D') output
        """
        B, T, N, D = x.shape
        
        # Reshape for Conv1d: (B*N, D, T)
        x = x.permute(0, 2, 3, 1).reshape(B * N, D, T)
        
        # Convolve over time
        out = self.conv(x)  # (B*N, D', T)
        
        # Reshape back: (B, T, N, D')
        D_out = out.shape[1]
        out = out.reshape(B, N, D_out, T).permute(0, 3, 1, 2)
        
        out = self.norm(out)
        out = self.act(out)
        
        return out


class SpatioTemporalBlock(nn.Module):
    """
    Combined spatial (graph) and temporal processing block.
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        
        # Temporal processing
        self.temporal_conv = TemporalConvBlock(hidden_dim, hidden_dim)
        
        # Spatial (graph) processing
        self.graph_conv = GraphConvLayer(hidden_dim, hidden_dim)
        
        # Combine
        self.combine = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        
        # Residual gate
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, D) input
            adj_norm: (N, N) normalized adjacency
            
        Returns:
            out: (B, T, N, D) output
        """
        B, T, N, D = x.shape
        
        # Temporal processing
        h_temp = self.temporal_conv(x)  # (B, T, N, D)
        
        # Spatial processing: apply graph conv at each time step
        x_flat = x.reshape(B * T, N, D)
        h_spatial = self.graph_conv(x_flat, adj_norm)
        h_spatial = h_spatial.reshape(B, T, N, D)
        
        # Combine temporal and spatial
        h_combined = torch.cat([h_temp, h_spatial], dim=-1)
        h = self.combine(h_combined)
        
        # Gated residual
        gate = self.gate(x)
        out = gate * h + (1 - gate) * x
        
        return out


class ConditionEncoder(nn.Module):
    """
    Encode the conditioning sequence (past observations).
    """
    def __init__(self, feat_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        
        self.layers = nn.ModuleList([
            TemporalConvBlock(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])
        
        # Aggregate temporal dimension
        self.temporal_agg = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
        )
        
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, x_cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_cond: (B, T_cond, N, feat_dim) conditioning sequence
            
        Returns:
            cond_emb: (B, N, hidden_dim) condition embedding per node
        """
        B, T, N, D = x_cond.shape
        
        # Project input
        h = self.input_proj(x_cond)  # (B, T, N, hidden)
        
        # Temporal processing
        for layer in self.layers:
            h = layer(h)  # (B, T, N, hidden)
        
        # Aggregate over time: (B, T, N, hidden) -> (B, N, hidden)
        h = h.permute(0, 2, 3, 1)  # (B, N, hidden, T)
        h = h.reshape(B * N, -1, T)  # (B*N, hidden, T)
        h = self.temporal_agg(h).squeeze(-1)  # (B*N, hidden)
        h = h.reshape(B, N, -1)  # (B, N, hidden)
        
        # Output projection
        cond_emb = self.output_proj(h)
        
        return cond_emb


class ConditionalVelocityGNN(nn.Module):
    """
    Conditional velocity field v_θ(x_t, t; G, x_cond) for flow matching.
    
    Architecture:
    1. Encode conditioning sequence (past observations)
    2. Embed flow time t
    3. Process current state x_t with spatio-temporal blocks
    4. Output velocity in same shape as input
    """
    def __init__(
        self,
        feat_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 4,
        time_embed_dim: int = 32,
        t_pred: int = 12,
    ):
        """
        Args:
            feat_dim: Input feature dimension (1 for speed only)
            hidden_dim: Hidden dimension
            num_layers: Number of spatio-temporal blocks
            time_embed_dim: Dimension of time embedding
            t_pred: Number of time steps to predict
        """
        super().__init__()
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.t_pred = t_pred
        
        # Time embedding
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        
        # Condition encoder
        self.cond_encoder = ConditionEncoder(feat_dim, hidden_dim)
        
        # Input projection (x_t + time_emb + cond_emb -> hidden)
        self.input_proj = nn.Linear(feat_dim + time_embed_dim + hidden_dim, hidden_dim)
        
        # Spatio-temporal blocks
        self.st_blocks = nn.ModuleList([
            SpatioTemporalBlock(hidden_dim) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
        )
        
        # Store normalized adjacency (set during forward or externally)
        self.register_buffer('adj_norm', None)
    
    def set_adjacency(self, adj_matrix: torch.Tensor):
        """
        Pre-compute and store normalized adjacency matrix.
        
        Args:
            adj_matrix: (N, N) adjacency matrix
        """
        # Add self-loops
        adj = adj_matrix + torch.eye(adj_matrix.shape[0], device=adj_matrix.device)
        
        # Compute D^{-1/2} A D^{-1/2}
        degree = adj.sum(dim=1)
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        
        # D^{-1/2} as diagonal
        adj_norm = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)
        
        self.adj_norm = adj_norm
    
    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_cond: torch.Tensor,
        adj_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute velocity v_θ(x_t, t; G, x_cond).
        
        Args:
            x_t: (B, T_pred, N, feat_dim) current state being flowed
            t: (B,) flow time in [0, 1]
            x_cond: (B, T_cond, N, feat_dim) conditioning (past observations)
            adj_norm: (N, N) normalized adjacency (optional, uses stored if None)
            
        Returns:
            v: (B, T_pred, N, feat_dim) velocity
        """
        if adj_norm is None:
            adj_norm = self.adj_norm
        
        B, T, N, D = x_t.shape
        
        # 1. Encode conditioning
        cond_emb = self.cond_encoder(x_cond)  # (B, N, hidden)
        
        # 2. Time embedding
        t_emb = self.time_embed(t)  # (B, time_dim)
        
        # 3. Expand embeddings to match x_t shape
        # cond_emb: (B, N, hidden) -> (B, T, N, hidden)
        cond_emb = cond_emb.unsqueeze(1).expand(-1, T, -1, -1)
        
        # t_emb: (B, time_dim) -> (B, T, N, time_dim)
        t_emb = t_emb.unsqueeze(1).unsqueeze(2).expand(-1, T, N, -1)
        
        # 4. Concatenate and project
        h = torch.cat([x_t, t_emb, cond_emb], dim=-1)  # (B, T, N, D + time + hidden)
        h = self.input_proj(h)  # (B, T, N, hidden)
        
        # 5. Spatio-temporal processing
        for block in self.st_blocks:
            h = block(h, adj_norm)
        
        # 6. Output velocity
        v = self.output_proj(h)  # (B, T, N, feat_dim)
        
        return v
