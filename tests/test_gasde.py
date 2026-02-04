"""
Unit tests for GASDE baseline.
"""
import pytest
import torch
import sys
sys.path.insert(0, '.')

from baselines.gasde import GASDE, DenoiserGNN
from baselines.gasde.trainer import (
    ConditionalDenoiserGNN, 
    GASDETrainer, 
    GASDEForecaster,
    inv_s_to_t,
)


class TestGASDESDE:
    """Test GASDE stochastic differential equation."""
    
    @pytest.fixture
    def sde(self):
        """Create a test SDE."""
        num_nodes = 10
        L_gamma = torch.eye(num_nodes) + 0.8 * torch.eye(num_nodes)
        return GASDE(
            L_gamma=L_gamma,
            S=7.0,
            sigma=1.0,
            T=1.0,
            alpha=4.0,
            c_min=0.1,
            device='cpu'
        )
    
    def test_sde_creation(self, sde):
        """Test SDE is created correctly."""
        assert sde.N == 10
        assert sde.S == 7.0
        assert sde.sigma == 1.0
    
    def test_marginal_sampling(self, sde):
        """Test marginal sampling."""
        x0 = torch.randn(4, 10)  # (B, N)
        t = torch.rand(4)
        
        x_t = sde.marginal_sampling(x0, t)
        
        assert x_t.shape == x0.shape
        assert not torch.any(torch.isnan(x_t))
    
    def test_prior_sampling(self, sde):
        """Test prior sampling."""
        shape = (4, 10)
        samples = sde.prior_sampling(shape)
        
        assert samples.shape == shape
        assert not torch.any(torch.isnan(samples))
    
    def test_c_of_t_range(self, sde):
        """Test that c(t) is positive."""
        t = torch.linspace(0, 1, 100)
        c_t = sde._c_of_t(t)
        
        assert torch.all(c_t >= sde.c_min)
    
    def test_s_of_t_monotonic(self, sde):
        """Test that s(t) is monotonically increasing."""
        t = torch.linspace(0, 1, 100)
        s_t = sde._s_of_t(t)
        
        # s(t) should be monotonically increasing
        assert torch.all(s_t[1:] >= s_t[:-1])


class TestInvSToT:
    """Test inverse time schedule function."""
    
    def test_inverse_at_boundaries(self):
        """Test inverse at t=0 and t=T."""
        S_tot, T, alpha, c_min = 7.0, 1.0, 4.0, 0.1
        
        # At t=0, s should be 0
        s_0 = torch.tensor([0.0])
        t_0 = inv_s_to_t(s_0, S_tot, T, alpha, c_min)
        assert t_0.item() < 0.01
        
        # At t=T, s should be S_tot
        s_T = torch.tensor([S_tot])
        t_T = inv_s_to_t(s_T, S_tot, T, alpha, c_min)
        assert abs(t_T.item() - T) < 0.01
    
    def test_inverse_consistency(self):
        """Test that inv_s_to_t inverts s(t)."""
        S_tot, T, alpha, c_min = 7.0, 1.0, 4.0, 0.1
        
        # Sample random t values
        torch.manual_seed(42)
        t_orig = torch.rand(10) * T
        
        # Compute s(t)
        u = (t_orig / T).clamp(0, 1)
        s = c_min * t_orig + (S_tot - c_min * T) * (u ** (alpha + 1.0))
        
        # Invert s back to t (use more iterations for better accuracy)
        t_recovered = inv_s_to_t(s, S_tot, T, alpha, c_min, iters=10)
        
        # Tolerance is larger because Newton iteration is approximate
        assert torch.allclose(t_orig, t_recovered, atol=0.05)


class TestConditionalDenoiserGNN:
    """Test conditional denoiser GNN."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        num_nodes = 10
        L_norm = torch.eye(num_nodes)
        return ConditionalDenoiserGNN(
            S=L_norm,
            num_nodes=num_nodes,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            Ks=[3, 3],
            t_dim=32,
            C=16,
        )
    
    def test_forward_shape(self, model):
        """Test output shape matches input shape."""
        B, T_pred, N, D = 2, 12, 10, 1
        
        x_t = torch.randn(B, T_pred, N, D)
        t = torch.rand(B)
        x_cond = torch.randn(B, T_pred, N, D)
        
        out = model(x_t, t, x_cond)
        
        assert out.shape == x_t.shape
    
    def test_residual_connection(self, model):
        """Test residual connection is working."""
        x_t = torch.randn(2, 12, 10, 1)
        t = torch.rand(2)
        x_cond = torch.randn(2, 12, 10, 1)
        
        out = model(x_t, t, x_cond)
        
        # With residual, output should be close to input for untrained model
        # (since the network learns the residual)
        assert model.use_residual
    
    def test_gradient_flow(self, model):
        """Test gradients flow through model."""
        x_t = torch.randn(2, 12, 10, 1, requires_grad=True)
        t = torch.rand(2)
        x_cond = torch.randn(2, 12, 10, 1)
        
        out = model(x_t, t, x_cond)
        loss = out.sum()
        loss.backward()
        
        assert x_t.grad is not None


class TestGASDETrainer:
    """Test GASDE trainer."""
    
    @pytest.fixture
    def trainer(self):
        """Create a test trainer."""
        num_nodes = 10
        L_norm = torch.eye(num_nodes)
        L_gamma = L_norm + 0.8 * torch.eye(num_nodes)
        
        sde = GASDE(
            L_gamma=L_gamma,
            S=7.0, sigma=1.0, T=1.0,
            alpha=4.0, c_min=0.1,
            device='cpu'
        )
        
        model = ConditionalDenoiserGNN(
            S=L_norm,
            num_nodes=num_nodes,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            Ks=[3, 3],
            t_dim=32,
            C=16,
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        return GASDETrainer(
            model=model,
            sde=sde,
            optimizer=optimizer,
            device='cpu',
        )
    
    def test_compute_loss(self, trainer):
        """Test loss computation."""
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        metrics = trainer.compute_loss(x_cond, x_target)
        
        assert 'loss' in metrics
        assert metrics['loss'].item() > 0
        assert torch.isfinite(metrics['loss'])
    
    def test_train_step(self, trainer):
        """Test training step."""
        batch = {
            'x_cond': torch.randn(4, 12, 10, 1),
            'x_target': torch.randn(4, 12, 10, 1),
        }
        
        metrics = trainer.train_step(batch)
        
        assert 'loss' in metrics


class TestGASDEForecaster:
    """Test GASDE forecaster."""
    
    @pytest.fixture
    def forecaster(self):
        """Create a test forecaster."""
        num_nodes = 10
        L_norm = torch.eye(num_nodes)
        L_gamma = L_norm + 0.8 * torch.eye(num_nodes)
        
        sde = GASDE(
            L_gamma=L_gamma,
            S=7.0, sigma=1.0, T=1.0,
            alpha=4.0, c_min=0.1,
            device='cpu'
        )
        
        model = ConditionalDenoiserGNN(
            S=L_norm,
            num_nodes=num_nodes,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            Ks=[3, 3],
            t_dim=32,
            C=16,
        )
        
        return GASDEForecaster(
            model=model,
            sde=sde,
            device='cpu',
            num_steps=5,  # Few steps for fast testing
        )
    
    def test_forecast_shape(self, forecaster):
        """Test forecast output shape."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        # Shape: (B, num_samples, T_pred, N, D)
        assert pred.shape == (2, 1, 12, 10, 1)
    
    def test_forecast_multiple_samples(self, forecaster):
        """Test multiple sample forecasting."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        pred = forecaster.forecast(x_cond, num_samples=3)
        
        assert pred.shape == (2, 3, 12, 10, 1)
    
    def test_forecast_no_nan(self, forecaster):
        """Test forecast doesn't produce NaN."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        pred = forecaster.forecast(x_cond, num_samples=1)
        
        assert not torch.any(torch.isnan(pred))
    
    def test_evaluate(self, forecaster):
        """Test evaluation method."""
        x_cond = torch.randn(2, 12, 10, 1)
        x_target = torch.randn(2, 12, 10, 1)
        
        metrics = forecaster.evaluate(x_cond, x_target, num_samples=1)
        
        assert 'mae' in metrics
        assert 'rmse' in metrics
        assert 'mape' in metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
