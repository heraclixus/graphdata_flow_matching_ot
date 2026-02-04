"""
Unit tests for inference/forecasting.
"""
import pytest
import torch
import sys
sys.path.insert(0, '.')

from src.inference.forecaster import FlowForecaster
from src.priors.gaussian_prior import GaussianPrior
from src.models.velocity_gnn import ConditionalVelocityGNN


class TestFlowForecaster:
    """Test flow forecaster."""
    
    @pytest.fixture
    def forecaster(self):
        """Create a test forecaster."""
        model = ConditionalVelocityGNN(
            feat_dim=1,
            hidden_dim=16,
            num_layers=2,
            time_embed_dim=8,
            t_pred=12
        )
        adj = torch.eye(10)
        model.set_adjacency(adj)
        
        prior = GaussianPrior(device='cpu')
        
        return FlowForecaster(
            model=model,
            prior=prior,
            device='cpu',
            num_steps=10,  # Few steps for fast testing
            solver='euler'
        )
    
    def test_forecast_shape(self, forecaster):
        """Test that forecast produces correct shape."""
        x_cond = torch.randn(2, 12, 10, 1)  # (B, T_cond, N, D)
        
        # Single sample forecast
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        # Output shape: (B, num_samples, T_pred, N, D)
        assert pred.shape == (2, 1, 12, 10, 1)
    
    def test_forecast_multiple_samples(self, forecaster):
        """Test forecasting with multiple samples."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        # Multiple samples
        preds = []
        for _ in range(3):
            pred = forecaster.forecast(x_cond, num_samples=1)
            preds.append(pred)
        
        # Samples should be different (stochastic)
        assert not torch.allclose(preds[0], preds[1], atol=0.1)
    
    def test_forecast_no_nan(self, forecaster):
        """Test that forecast doesn't produce NaN."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        assert not torch.any(torch.isnan(pred))
        assert not torch.any(torch.isinf(pred))


class TestODESolvers:
    """Test different ODE solvers."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        model = ConditionalVelocityGNN(
            feat_dim=1, hidden_dim=16, num_layers=2,
            time_embed_dim=8, t_pred=12
        )
        adj = torch.eye(10)
        model.set_adjacency(adj)
        return model
    
    def test_euler_solver(self, model):
        """Test Euler solver."""
        prior = GaussianPrior(device='cpu')
        forecaster = FlowForecaster(
            model=model, prior=prior, device='cpu',
            num_steps=10, solver='euler'
        )
        
        x_cond = torch.randn(2, 12, 10, 1)
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        # Shape: (B, num_samples, T, N, D)
        assert pred.shape == (2, 1, 12, 10, 1)
        assert torch.all(torch.isfinite(pred))
    
    def test_midpoint_solver(self, model):
        """Test Midpoint solver."""
        prior = GaussianPrior(device='cpu')
        forecaster = FlowForecaster(
            model=model, prior=prior, device='cpu',
            num_steps=10, solver='midpoint'
        )
        
        x_cond = torch.randn(2, 12, 10, 1)
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        # Shape: (B, num_samples, T, N, D)
        assert pred.shape == (2, 1, 12, 10, 1)
        assert torch.all(torch.isfinite(pred))
    
    def test_rk4_solver(self, model):
        """Test RK4 solver."""
        prior = GaussianPrior(device='cpu')
        forecaster = FlowForecaster(
            model=model, prior=prior, device='cpu',
            num_steps=10, solver='rk4'
        )
        
        x_cond = torch.randn(2, 12, 10, 1)
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        # Shape: (B, num_samples, T, N, D)
        assert pred.shape == (2, 1, 12, 10, 1)
        assert torch.all(torch.isfinite(pred))
    
    def test_solver_produces_output(self, model):
        """Test that different solvers all produce valid outputs."""
        prior = GaussianPrior(device='cpu')
        x_cond = torch.randn(2, 12, 10, 1)
        
        for solver in ['euler', 'midpoint', 'rk4']:
            forecaster = FlowForecaster(
                model=model, prior=prior, device='cpu',
                num_steps=5, solver=solver
            )
            
            pred = forecaster.forecast(x_cond, num_samples=1)
            
            # All should produce valid finite outputs
            assert torch.all(torch.isfinite(pred)), f"{solver} produced non-finite values"


class TestEvaluation:
    """Test evaluation metrics."""
    
    @pytest.fixture
    def forecaster(self):
        """Create a test forecaster."""
        model = ConditionalVelocityGNN(
            feat_dim=1, hidden_dim=16, num_layers=2,
            time_embed_dim=8, t_pred=12
        )
        adj = torch.eye(10)
        model.set_adjacency(adj)
        prior = GaussianPrior(device='cpu')
        
        return FlowForecaster(
            model=model, prior=prior, device='cpu',
            num_steps=10, solver='euler'
        )
    
    def test_forecast_and_compute_metrics(self, forecaster):
        """Test forecasting and computing metrics manually."""
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        # Generate predictions
        pred = forecaster.forecast(x_cond, num_samples=1)
        pred = pred.squeeze(1)  # Remove samples dim: (B, T, N, D)
        
        # Compute MAE
        mae = (pred - x_target).abs().mean().item()
        assert mae >= 0
        
        # Compute RMSE
        rmse = ((pred - x_target) ** 2).mean().sqrt().item()
        assert rmse >= 0
    
    def test_multiple_sample_variance(self, forecaster):
        """Test that multiple samples give variance estimates."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        # Generate multiple samples
        pred = forecaster.forecast(x_cond, num_samples=5)
        
        # Shape: (B, 5, T, N, D)
        assert pred.shape == (2, 5, 12, 10, 1)
        
        # Compute sample variance across samples dimension
        var = pred.var(dim=1)
        assert var.shape == (2, 12, 10, 1)
        
        # Variance should be non-negative
        assert torch.all(var >= 0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
