"""
MLP-based Velocity Field (no graph structure).

This serves as a baseline to test if graph structure in the velocity field
is necessary when using a graph-informed prior.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .time_embedding import SinusoidalTimeEmbedding


class TemporalMLPBlock(nn.Module):
    """
    MLP block that processes temporal features.
    Treats each node independently (no message passing).
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, D) input
            
        Returns:
            out: (B, T, N, D) output
        """
        # Residual connection
        return x + self.mlp(self.norm(x))


class TemporalConv1DBlock(nn.Module):
    """
    1D convolution over temporal dimension (per node).
    """
    def __init__(self, hidden_dim: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=padding)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, D) input
            
        Returns:
            out: (B, T, N, D) output
        """
        B, T, N, D = x.shape
        
        # Reshape for Conv1d: (B*N, D, T)
        x_reshaped = x.permute(0, 2, 3, 1).reshape(B * N, D, T)
        
        # Convolve
        out = self.conv(x_reshaped)  # (B*N, D, T)
        
        # Reshape back: (B, T, N, D)
        out = out.reshape(B, N, D, T).permute(0, 3, 1, 2)
        
        out = self.norm(out)
        out = self.act(out)
        
        return out


class MLPConditionEncoder(nn.Module):
    """
    Encode conditioning sequence using MLP (no graph structure).
    """
    def __init__(self, feat_dim: int, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        
        self.layers = nn.ModuleList([
            TemporalConv1DBlock(hidden_dim)
            for _ in range(num_layers)
        ])
        
        # Aggregate temporal dimension
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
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
        
        # Pool over time: (B, T, N, hidden) -> (B, N, hidden)
        h = h.permute(0, 2, 3, 1)  # (B, N, hidden, T)
        h = h.reshape(B * N, -1, T)  # (B*N, hidden, T)
        h = self.temporal_pool(h).squeeze(-1)  # (B*N, hidden)
        h = h.reshape(B, N, -1)  # (B, N, hidden)
        
        return self.output_proj(h)


class ConditionalVelocityMLP(nn.Module):
    """
    MLP-based velocity field v_θ(x_t, t; x_cond) for flow matching.
    
    This model does NOT use graph structure - treats each node independently.
    Useful as a baseline to test if GNN is necessary.
    
    Architecture:
    1. Encode conditioning sequence (past observations) per node
    2. Embed flow time t
    3. Process current state x_t with MLP blocks (no message passing)
    4. Output velocity in same shape as input
    """
    def __init__(
        self,
        feat_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 4,
        time_embed_dim: int = 32,
        t_pred: int = 12,
        num_nodes: int = None,  # Optional, for node embeddings
        use_node_embed: bool = False,
    ):
        """
        Args:
            feat_dim: Input feature dimension (1 for speed only)
            hidden_dim: Hidden dimension
            num_layers: Number of MLP blocks
            time_embed_dim: Dimension of time embedding
            t_pred: Number of time steps to predict
            num_nodes: Number of nodes (required if use_node_embed=True)
            use_node_embed: Whether to use learnable node embeddings
        """
        super().__init__()
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.t_pred = t_pred
        self.use_node_embed = use_node_embed
        
        # Time embedding
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        
        # Optional node embeddings (to distinguish nodes without graph)
        if use_node_embed and num_nodes is not None:
            self.node_embed = nn.Embedding(num_nodes, hidden_dim // 2)
            input_dim = feat_dim + time_embed_dim + hidden_dim + hidden_dim // 2
        else:
            self.node_embed = None
            input_dim = feat_dim + time_embed_dim + hidden_dim
        
        # Condition encoder
        self.cond_encoder = MLPConditionEncoder(feat_dim, hidden_dim)
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # MLP blocks (no graph structure)
        self.mlp_blocks = nn.ModuleList([
            TemporalMLPBlock(hidden_dim) for _ in range(num_layers)
        ])
        
        # Temporal mixing (optional - helps capture temporal patterns)
        self.temporal_convs = nn.ModuleList([
            TemporalConv1DBlock(hidden_dim) for _ in range(num_layers // 2)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
        )
        
        # For compatibility with GNN interface
        self.adj_norm = None
    
    def set_adjacency(self, adj_matrix: torch.Tensor):
        """
        Dummy method for interface compatibility with GNN model.
        MLP doesn't use adjacency, but we store num_nodes for node embeddings.
        """
        num_nodes = adj_matrix.shape[0]
        if self.node_embed is None and self.use_node_embed:
            # Lazily create node embeddings if requested
            self.node_embed = nn.Embedding(num_nodes, self.hidden_dim // 2).to(adj_matrix.device)
    
    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_cond: torch.Tensor,
        adj_norm: Optional[torch.Tensor] = None,  # Ignored for MLP
    ) -> torch.Tensor:
        """
        Compute velocity v_θ(x_t, t; x_cond).
        
        Args:
            x_t: (B, T_pred, N, feat_dim) current state being flowed
            t: (B,) flow time in [0, 1]
            x_cond: (B, T_cond, N, feat_dim) conditioning (past observations)
            adj_norm: Ignored (for interface compatibility)
            
        Returns:
            v: (B, T_pred, N, feat_dim) velocity
        """
        B, T, N, D = x_t.shape
        
        # 1. Encode conditioning
        cond_emb = self.cond_encoder(x_cond)  # (B, N, hidden)
        
        # 2. Time embedding
        t_emb = self.time_embed(t)  # (B, time_dim)
        
        # 3. Expand embeddings
        cond_emb = cond_emb.unsqueeze(1).expand(-1, T, -1, -1)  # (B, T, N, hidden)
        t_emb = t_emb.unsqueeze(1).unsqueeze(2).expand(-1, T, N, -1)  # (B, T, N, time_dim)
        
        # 4. Concatenate inputs
        inputs = [x_t, t_emb, cond_emb]
        
        # Optional: add node embeddings
        if self.node_embed is not None:
            node_ids = torch.arange(N, device=x_t.device)
            n_emb = self.node_embed(node_ids)  # (N, hidden//2)
            n_emb = n_emb.unsqueeze(0).unsqueeze(1).expand(B, T, -1, -1)  # (B, T, N, hidden//2)
            inputs.append(n_emb)
        
        h = torch.cat(inputs, dim=-1)
        h = self.input_proj(h)  # (B, T, N, hidden)
        
        # 5. Process through MLP blocks
        for i, block in enumerate(self.mlp_blocks):
            h = block(h)
            
            # Interleave temporal convolutions
            if i < len(self.temporal_convs):
                h = h + self.temporal_convs[i](h)
        
        # 6. Output velocity
        v = self.output_proj(h)  # (B, T, N, feat_dim)
        
        return v
