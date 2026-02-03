"""
Gaussian prior distributions for flow matching.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class GaussianPrior:
    """
    Simple isotropic Gaussian prior N(0, I).
    """
    def __init__(self, device: str = 'cpu'):
        self.device = device
    
    def sample(self, shape: Tuple[int, ...]) -> torch.Tensor:
        """
        Sample from N(0, I).
        
        Args:
            shape: Shape of samples, e.g., (B, T, N, D)
            
        Returns:
            samples: Tensor of shape `shape`
        """
        return torch.randn(shape, device=self.device)
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Log probability under N(0, I).
        
        Args:
            x: (B, ...) samples
            
        Returns:
            log_p: (B,) log probabilities
        """
        # Flatten all dimensions except batch
        x_flat = x.view(x.shape[0], -1)
        dim = x_flat.shape[1]
        
        # log p(x) = -0.5 * (d * log(2π) + ||x||²)
        log_p = -0.5 * (dim * np.log(2 * np.pi) + (x_flat ** 2).sum(dim=1))
        return log_p


class GraphGaussianPrior:
    """
    Graph-aware Gaussian prior with Laplacian-based covariance.
    
    C_G = (L_G + αI)^{-s} induces smooth priors on the graph.
    
    For spatial-temporal data:
        C = C_time ⊗ C_space
    where C_space = (L_G + αI)^{-s}
    """
    def __init__(
        self,
        laplacian: torch.Tensor,
        alpha: float = 0.1,
        s: float = 1.0,
        temporal_correlation: float = 0.0,
        device: str = 'cpu',
    ):
        """
        Args:
            laplacian: (N, N) graph Laplacian matrix
            alpha: Regularization parameter (> 0)
            s: Smoothness exponent (> 0)
            temporal_correlation: Correlation between adjacent time steps
            device: Device to use
        """
        self.device = device
        self.alpha = alpha
        self.s = s
        self.temporal_correlation = temporal_correlation
        
        # Move Laplacian to device
        L = laplacian.to(device)
        self.num_nodes = L.shape[0]
        
        # Compute spectral decomposition of (L + αI)
        L_reg = L + alpha * torch.eye(L.shape[0], device=device)
        eigvals, eigvecs = torch.linalg.eigh(L_reg)
        
        # Clamp eigenvalues to avoid numerical issues
        # Eigenvalues should be >= alpha, but numerical errors can make them smaller
        eigvals = torch.clamp(eigvals, min=alpha * 0.5)
        
        # Store for sampling
        self.eigvals = eigvals
        self.eigvecs = eigvecs
        
        # C = (L + αI)^{-s} has eigenvalues λ^{-s}
        self.cov_eigvals = eigvals ** (-s)
        
        # For sampling: C^{1/2} has eigenvalues λ^{-s/2}
        self.sqrt_cov_eigvals = eigvals ** (-s / 2)
        
        # Clamp to avoid extreme values that cause NaN
        max_scale = 100.0  # Maximum scaling factor
        self.sqrt_cov_eigvals = torch.clamp(self.sqrt_cov_eigvals, max=max_scale)
        
        # Print statistics for debugging
        print(f"  GraphGaussianPrior initialized:")
        print(f"    Eigenvalue range: [{eigvals.min():.4f}, {eigvals.max():.4f}]")
        print(f"    Sqrt cov eigenvalue range: [{self.sqrt_cov_eigvals.min():.4f}, {self.sqrt_cov_eigvals.max():.4f}]")
        print(f"    Expected sample std (approx): {self.sqrt_cov_eigvals.mean():.4f}")
    
    def sample(self, batch_size: int, seq_len: int, feat_dim: int = 1) -> torch.Tensor:
        """
        Sample from the graph Gaussian prior.
        
        Args:
            batch_size: Number of samples
            seq_len: Temporal sequence length
            feat_dim: Feature dimension
            
        Returns:
            samples: (B, T, N, D) samples
        """
        N = self.num_nodes
        
        # Sample standard Gaussian
        z = torch.randn(batch_size, seq_len, N, feat_dim, device=self.device)
        
        # Apply spatial covariance: z_spatial = U @ diag(λ^{-s/2}) @ U^T @ z
        # For each (b, t, d), transform z[:, :, :, d] -> (B, T, N)
        
        # Reshape for efficient matmul: (B*T*D, N)
        z_flat = z.permute(0, 1, 3, 2).reshape(-1, N)  # (B*T*D, N)
        
        # Transform to spectral domain
        z_spectral = z_flat @ self.eigvecs  # (B*T*D, N)
        
        # Scale by sqrt of eigenvalues
        z_scaled = z_spectral * self.sqrt_cov_eigvals.unsqueeze(0)
        
        # Transform back to spatial domain
        samples_flat = z_scaled @ self.eigvecs.T  # (B*T*D, N)
        
        # Reshape back: (B, T, D, N) -> (B, T, N, D)
        samples = samples_flat.reshape(batch_size, seq_len, feat_dim, N)
        samples = samples.permute(0, 1, 3, 2)
        
        # Optional: add temporal correlation
        if self.temporal_correlation > 0:
            samples = self._add_temporal_correlation(samples)
        
        return samples
    
    def _add_temporal_correlation(self, samples: torch.Tensor) -> torch.Tensor:
        """Add AR(1) temporal correlation."""
        rho = self.temporal_correlation
        B, T, N, D = samples.shape
        
        # AR(1) process: x_t = rho * x_{t-1} + sqrt(1 - rho²) * ε_t
        correlated = torch.zeros_like(samples)
        correlated[:, 0] = samples[:, 0]
        
        scale = np.sqrt(1 - rho ** 2)
        for t in range(1, T):
            correlated[:, t] = rho * correlated[:, t-1] + scale * samples[:, t]
        
        return correlated
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability under the graph Gaussian.
        
        Args:
            x: (B, T, N, D) samples
            
        Returns:
            log_p: (B,) log probabilities
        """
        B, T, N, D = x.shape
        
        # Transform to spectral domain
        x_flat = x.permute(0, 1, 3, 2).reshape(-1, N)  # (B*T*D, N)
        x_spectral = x_flat @ self.eigvecs  # (B*T*D, N)
        
        # Compute quadratic form: x^T C^{-1} x = sum_i λ_i^s * |x_i|²
        # where λ_i are eigenvalues of (L + αI)
        precision_eigvals = self.eigvals ** self.s
        quadratic = (x_spectral ** 2) * precision_eigvals.unsqueeze(0)
        quadratic = quadratic.sum(dim=1)  # (B*T*D,)
        quadratic = quadratic.reshape(B, T * D).sum(dim=1)  # (B,)
        
        # Log determinant of C: log|C| = -s * sum(log(λ_i))
        log_det = -self.s * self.eigvals.log().sum()
        total_log_det = T * D * log_det
        
        # Log probability
        dim = T * N * D
        log_p = -0.5 * (dim * np.log(2 * np.pi) + total_log_det + quadratic)
        
        return log_p
