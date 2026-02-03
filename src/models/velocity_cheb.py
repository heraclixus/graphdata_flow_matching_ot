"""
Chebyshev Polynomial GNN Velocity Field.

Implements MPNN as polynomial in graph Laplacian:
    MPNN(x) = σ(Σₖ Tₖ(L̃_G) x Wₖ)

where Tₖ are Chebyshev polynomials and L̃_G is the scaled Laplacian.

This parameterization is more principled as it directly connects to the
spectral structure used in the Graph Gaussian prior.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math

from .time_embedding import SinusoidalTimeEmbedding


class ChebConvLayer(nn.Module):
    """
    Chebyshev spectral graph convolution.
    
    Implements: y = Σₖ Tₖ(L̃) x Wₖ
    
    where:
    - L̃ = 2L/λ_max - I (scaled Laplacian with eigenvalues in [-1, 1])
    - Tₖ are Chebyshev polynomials (computed via recurrence)
    
    This is equivalent to K-hop message passing but with spectral filtering.
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        K: int = 3,
        bias: bool = True,
    ):
        """
        Args:
            in_dim: Input feature dimension
            out_dim: Output feature dimension
            K: Order of Chebyshev polynomials (K-hop receptive field)
            bias: Whether to use bias
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.K = K
        
        # Learnable weights for each polynomial order
        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(in_dim, out_dim))
            for _ in range(K)
        ])
        
        if bias:
            self.bias = nn.Parameter(torch.empty(out_dim))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        for w in self.weights:
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_dim
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(
        self,
        x: torch.Tensor,
        L_scaled: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, N, D) node features
            L_scaled: (N, N) scaled Laplacian (eigenvalues in [-1, 1])
            
        Returns:
            out: (B, N, D') output features
        """
        B, N, D = x.shape
        
        # Chebyshev recurrence: T_0(x) = 1, T_1(x) = x, T_k(x) = 2x*T_{k-1}(x) - T_{k-2}(x)
        
        # T_0(L) @ x = x
        T_0 = x  # (B, N, D)
        out = T_0 @ self.weights[0]  # (B, N, out_dim)
        
        if self.K > 1:
            # T_1(L) @ x = L @ x
            T_1 = torch.matmul(L_scaled, x)  # (B, N, D)
            out = out + T_1 @ self.weights[1]
            
            # Higher order terms via recurrence
            T_k_minus_2 = T_0
            T_k_minus_1 = T_1
            
            for k in range(2, self.K):
                # T_k = 2 * L @ T_{k-1} - T_{k-2}
                T_k = 2 * torch.matmul(L_scaled, T_k_minus_1) - T_k_minus_2
                out = out + T_k @ self.weights[k]
                
                T_k_minus_2 = T_k_minus_1
                T_k_minus_1 = T_k
        
        if self.bias is not None:
            out = out + self.bias
        
        return out


class ChebSpatioTemporalBlock(nn.Module):
    """
    Spatio-temporal block using Chebyshev graph convolution.
    """
    def __init__(self, hidden_dim: int, K: int = 3):
        super().__init__()
        
        # Temporal processing (1D conv over time)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        
        # Spatial processing (Chebyshev graph conv)
        self.cheb_conv = ChebConvLayer(hidden_dim, hidden_dim, K=K)
        
        # Combine
        self.combine = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        
        # Layer norm
        self.norm = nn.LayerNorm(hidden_dim)
        
        # Residual gate
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor, L_scaled: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, N, D) input
            L_scaled: (N, N) scaled Laplacian
            
        Returns:
            out: (B, T, N, D) output
        """
        B, T, N, D = x.shape
        
        # Temporal processing
        x_temp = x.permute(0, 2, 3, 1).reshape(B * N, D, T)  # (B*N, D, T)
        h_temp = self.temporal_conv(x_temp)  # (B*N, D, T)
        h_temp = h_temp.reshape(B, N, D, T).permute(0, 3, 1, 2)  # (B, T, N, D)
        
        # Spatial processing (apply Cheb conv at each time step)
        x_flat = x.reshape(B * T, N, D)  # (B*T, N, D)
        h_spatial = self.cheb_conv(x_flat, L_scaled)  # (B*T, N, D)
        h_spatial = h_spatial.reshape(B, T, N, D)
        
        # Combine
        h_combined = torch.cat([h_temp, h_spatial], dim=-1)
        h = self.combine(h_combined)
        h = self.norm(h)
        
        # Gated residual
        gate = self.gate(x)
        out = gate * h + (1 - gate) * x
        
        return out


class ChebConditionEncoder(nn.Module):
    """
    Encode conditioning sequence using Chebyshev graph convolutions.
    """
    def __init__(self, feat_dim: int, hidden_dim: int, K: int = 3, num_layers: int = 2):
        super().__init__()
        
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        
        self.layers = nn.ModuleList([
            ChebConvLayer(hidden_dim, hidden_dim, K=K)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, x_cond: torch.Tensor, L_scaled: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_cond: (B, T_cond, N, feat_dim)
            L_scaled: (N, N) scaled Laplacian
            
        Returns:
            cond_emb: (B, N, hidden_dim)
        """
        B, T, N, D = x_cond.shape
        
        # Project input
        h = self.input_proj(x_cond)  # (B, T, N, hidden)
        
        # Apply Cheb convs at each time step
        h_flat = h.reshape(B * T, N, -1)  # (B*T, N, hidden)
        for layer, norm in zip(self.layers, self.norms):
            h_flat = F.gelu(norm(layer(h_flat, L_scaled)))
        h = h_flat.reshape(B, T, N, -1)  # (B, T, N, hidden)
        
        # Pool over time
        h = h.permute(0, 2, 3, 1)  # (B, N, hidden, T)
        h = h.reshape(B * N, -1, T)
        h = self.temporal_pool(h).squeeze(-1)  # (B*N, hidden)
        h = h.reshape(B, N, -1)
        
        return self.output_proj(h)


class ConditionalVelocityCheb(nn.Module):
    """
    Velocity field using Chebyshev polynomial graph convolutions.
    
    This parameterization directly connects to the spectral theory:
    - Prior uses (L + αI)^{-s} which has spectral interpretation
    - Velocity field uses Σₖ Tₖ(L̃) which is also spectral
    
    The Chebyshev basis provides:
    1. Multi-hop message passing (K-hop receptive field)
    2. Spectral filtering with learnable frequency response
    3. Numerical stability (Chebyshev polynomials are bounded in [-1, 1])
    """
    def __init__(
        self,
        feat_dim: int = 1,
        hidden_dim: int = 64,
        num_layers: int = 4,
        time_embed_dim: int = 32,
        t_pred: int = 12,
        K: int = 3,  # Chebyshev polynomial order
    ):
        """
        Args:
            feat_dim: Input feature dimension
            hidden_dim: Hidden dimension
            num_layers: Number of spatio-temporal blocks
            time_embed_dim: Time embedding dimension
            t_pred: Prediction horizon
            K: Order of Chebyshev polynomials (K-hop receptive field)
        """
        super().__init__()
        
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.t_pred = t_pred
        self.K = K
        
        # Time embedding
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        
        # Condition encoder
        self.cond_encoder = ChebConditionEncoder(feat_dim, hidden_dim, K=K)
        
        # Input projection
        self.input_proj = nn.Linear(feat_dim + time_embed_dim + hidden_dim, hidden_dim)
        
        # Spatio-temporal blocks
        self.st_blocks = nn.ModuleList([
            ChebSpatioTemporalBlock(hidden_dim, K=K) for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
        )
        
        # Store scaled Laplacian
        self.register_buffer('L_scaled', None)
        self.register_buffer('lambda_max', None)
    
    def set_adjacency(self, adj_matrix: torch.Tensor):
        """
        Compute and store scaled Laplacian from adjacency matrix.
        
        L̃ = 2L/λ_max - I  (eigenvalues in [-1, 1])
        """
        device = adj_matrix.device
        N = adj_matrix.shape[0]
        
        # Compute Laplacian: L = D - A
        adj = adj_matrix + torch.eye(N, device=device)  # Add self-loops
        degree = adj.sum(dim=1)
        D = torch.diag(degree)
        L = D - adj
        
        # Compute normalized Laplacian: L_norm = D^{-1/2} L D^{-1/2}
        d_inv_sqrt = torch.pow(degree, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        D_inv_sqrt = torch.diag(d_inv_sqrt)
        L_norm = D_inv_sqrt @ L @ D_inv_sqrt
        
        # Estimate lambda_max (largest eigenvalue)
        # For normalized Laplacian, lambda_max <= 2
        lambda_max = torch.tensor(2.0, device=device)
        
        # Scale Laplacian: L̃ = 2L/λ_max - I
        L_scaled = 2.0 * L_norm / lambda_max - torch.eye(N, device=device)
        
        self.L_scaled = L_scaled
        self.lambda_max = lambda_max
        
        print(f"  ChebGNN: K={self.K}, lambda_max={lambda_max.item():.2f}")
    
    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        x_cond: torch.Tensor,
        adj_norm: Optional[torch.Tensor] = None,  # Ignored, uses L_scaled
    ) -> torch.Tensor:
        """
        Compute velocity v_θ(x_t, t; G, x_cond).
        
        Args:
            x_t: (B, T_pred, N, feat_dim) current state
            t: (B,) flow time in [0, 1]
            x_cond: (B, T_cond, N, feat_dim) conditioning
            adj_norm: Ignored (for interface compatibility)
            
        Returns:
            v: (B, T_pred, N, feat_dim) velocity
        """
        B, T, N, D = x_t.shape
        
        # 1. Encode conditioning
        cond_emb = self.cond_encoder(x_cond, self.L_scaled)  # (B, N, hidden)
        
        # 2. Time embedding
        t_emb = self.time_embed(t)  # (B, time_dim)
        
        # 3. Expand embeddings
        cond_emb = cond_emb.unsqueeze(1).expand(-1, T, -1, -1)
        t_emb = t_emb.unsqueeze(1).unsqueeze(2).expand(-1, T, N, -1)
        
        # 4. Concatenate and project
        h = torch.cat([x_t, t_emb, cond_emb], dim=-1)
        h = self.input_proj(h)
        
        # 5. Spatio-temporal processing
        for block in self.st_blocks:
            h = block(h, self.L_scaled)
        
        # 6. Output velocity
        v = self.output_proj(h)
        
        return v
