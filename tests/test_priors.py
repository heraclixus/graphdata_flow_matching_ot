"""
Unit tests for prior distributions.
"""
import pytest
import torch
import numpy as np
import sys
sys.path.insert(0, '.')

from src.priors.gaussian_prior import GaussianPrior, GraphGaussianPrior


class TestGaussianPrior:
    """Test standard Gaussian prior."""
    
    def test_sample_shape(self):
        """Test that samples have correct shape."""
        prior = GaussianPrior(device='cpu')
        shape = (4, 12, 10, 1)  # (B, T, N, D)
        
        samples = prior.sample(shape)
        
        assert samples.shape == shape
    
    def test_sample_statistics(self):
        """Test that samples have approximately correct statistics."""
        prior = GaussianPrior(device='cpu')
        shape = (1000, 12, 10, 1)
        
        samples = prior.sample(shape)
        
        # Mean should be close to 0
        assert abs(samples.mean().item()) < 0.1
        # Std should be close to 1
        assert abs(samples.std().item() - 1.0) < 0.1
    
    def test_sample_independence(self):
        """Test that different samples are independent."""
        prior = GaussianPrior(device='cpu')
        shape = (100, 12, 10, 1)
        
        s1 = prior.sample(shape)
        s2 = prior.sample(shape)
        
        # Samples should be different
        assert not torch.allclose(s1, s2)
    
    def test_device_placement(self):
        """Test samples are on correct device."""
        prior = GaussianPrior(device='cpu')
        samples = prior.sample((4, 12, 10, 1))
        
        assert samples.device.type == 'cpu'


class TestGraphGaussianPrior:
    """Test graph-aware Gaussian prior."""
    
    @pytest.fixture
    def laplacian(self):
        """Create a test graph Laplacian."""
        num_nodes = 10
        # Create a simple graph (ring + some random edges)
        adj = torch.zeros(num_nodes, num_nodes)
        for i in range(num_nodes):
            adj[i, (i + 1) % num_nodes] = 1
            adj[(i + 1) % num_nodes, i] = 1
        # Add some random edges
        adj = adj + 0.5 * torch.rand(num_nodes, num_nodes)
        adj = (adj + adj.T) / 2  # Symmetrize
        adj.fill_diagonal_(0)
        
        # Compute Laplacian: L = D - A
        degree = adj.sum(dim=1)
        L = torch.diag(degree) - adj
        return L
    
    def test_sample_shape(self, laplacian):
        """Test that samples have correct shape."""
        prior = GraphGaussianPrior(
            laplacian=laplacian,
            alpha=1.0,
            s=1.0,
            device='cpu'
        )
        
        batch_size = 4
        seq_len = 12
        feat_dim = 1
        
        samples = prior.sample(batch_size, seq_len, feat_dim)
        
        assert samples.shape == (batch_size, seq_len, 10, feat_dim)
    
    def test_alpha_regularization(self, laplacian):
        """Test that alpha regularization affects samples."""
        prior_low_alpha = GraphGaussianPrior(laplacian, alpha=0.1, s=1.0, device='cpu')
        prior_high_alpha = GraphGaussianPrior(laplacian, alpha=10.0, s=1.0, device='cpu')
        
        # Set same seed for comparison
        torch.manual_seed(42)
        s1 = prior_low_alpha.sample(100, 12, 1)
        
        torch.manual_seed(42)
        s2 = prior_high_alpha.sample(100, 12, 1)
        
        # Higher alpha should give smaller variance
        assert s1.std() > s2.std()
    
    def test_smoothness_parameter(self, laplacian):
        """Test that smoothness parameter s affects samples."""
        prior_s1 = GraphGaussianPrior(laplacian, alpha=1.0, s=1.0, device='cpu')
        prior_s2 = GraphGaussianPrior(laplacian, alpha=1.0, s=2.0, device='cpu')
        
        # Higher s should give smoother (lower variance) samples
        s1 = prior_s1.sample(100, 12, 1)
        s2 = prior_s2.sample(100, 12, 1)
        
        # s=2 should have smaller variance than s=1 (more smoothing)
        assert s2.std() < s1.std()
    
    def test_eigenvalue_clamping(self, laplacian):
        """Test that eigenvalues are properly clamped for stability."""
        prior = GraphGaussianPrior(
            laplacian=laplacian,
            alpha=1.0,
            s=1.0,
            device='cpu'
        )
        
        # sqrt_cov_eigvals should be finite and not too large
        assert torch.all(torch.isfinite(prior.sqrt_cov_eigvals))
        assert prior.sqrt_cov_eigvals.max() <= 100.0
    
    def test_no_nan_samples(self, laplacian):
        """Test that samples don't contain NaN values."""
        prior = GraphGaussianPrior(
            laplacian=laplacian,
            alpha=1.0,
            s=1.0,
            device='cpu'
        )
        
        for _ in range(10):
            samples = prior.sample(8, 12, 1)
            assert not torch.any(torch.isnan(samples))
            assert not torch.any(torch.isinf(samples))


class TestPriorConsistency:
    """Test consistency between prior types."""
    
    def test_both_priors_produce_valid_samples(self):
        """Test that both priors produce valid samples."""
        # Standard Gaussian
        gauss_prior = GaussianPrior(device='cpu')
        gauss_samples = gauss_prior.sample((4, 12, 10, 1))
        
        assert torch.all(torch.isfinite(gauss_samples))
        
        # Graph Gaussian
        L = torch.eye(10)  # Simple identity Laplacian
        graph_prior = GraphGaussianPrior(L, alpha=1.0, s=1.0, device='cpu')
        graph_samples = graph_prior.sample(4, 12, 1)
        
        assert torch.all(torch.isfinite(graph_samples))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
