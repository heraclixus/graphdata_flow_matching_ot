"""
Unit tests for DiffSTG baseline.
"""
import pytest
import torch
import numpy as np
import sys
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
sys.path.insert(0, '.')

from baselines.diffstg.trainer import (
    DiffSTGWrapper, DiffSTGTrainer, DiffSTGForecaster, create_diffstg_config
)


class TestDiffSTGConfig:
    """Test DiffSTG configuration."""
    
    def test_create_config(self):
        """Test config creation."""
        num_nodes = 10
        adj = np.eye(num_nodes)
        
        config = create_diffstg_config(
            num_nodes=num_nodes,
            adj_matrix=adj,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            hidden_dim=32,
            n_diffusion_steps=50,
            device='cpu',
        )
        
        assert config.N == 50
        assert config.V == num_nodes
        assert config.d_h == 32
    
    def test_config_has_required_fields(self):
        """Test config has all required fields."""
        config = create_diffstg_config(
            num_nodes=10,
            adj_matrix=np.eye(10),
            device='cpu',
        )
        
        required = ['N', 'V', 'd_h', 'F', 'T_h', 'T_p', 'A', 'device',
                   'epsilon_theta', 'beta_schedule', 'sample_strategy']
        for field in required:
            assert hasattr(config, field), f"Missing field: {field}"


class TestDiffSTGWrapper:
    """Test DiffSTG model wrapper."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        num_nodes = 10
        adj = np.random.rand(num_nodes, num_nodes)
        adj = (adj + adj.T) / 2
        np.fill_diagonal(adj, 0)
        
        config = create_diffstg_config(
            num_nodes=num_nodes,
            adj_matrix=adj,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            hidden_dim=32,
            n_diffusion_steps=10,
            sample_steps=3,
            device='cpu',
        )
        return DiffSTGWrapper(config)
    
    def test_compute_loss(self, model):
        """Test loss computation."""
        x_cond = torch.randn(2, 12, 10, 1)
        x_target = torch.randn(2, 12, 10, 1)
        
        loss = model.compute_loss(x_cond, x_target)
        
        assert loss.item() > 0
        assert torch.isfinite(loss)
    
    def test_forward_inference(self, model):
        """Test forward pass for inference."""
        model.eval()
        model.diffstg.set_ddim_sample_steps(2)
        
        x_cond = torch.randn(2, 12, 10, 1)
        
        with torch.no_grad():
            pred = model(x_cond, n_samples=1)
        
        # Output: (B, n_samples, T_pred, N, D)
        assert pred.shape == (2, 1, 12, 10, 1)
    
    def test_gradient_flow(self, model):
        """Test gradients flow through model."""
        x_cond = torch.randn(2, 12, 10, 1)
        x_target = torch.randn(2, 12, 10, 1, requires_grad=True)
        
        loss = model.compute_loss(x_cond, x_target)
        loss.backward()
        
        # Check some parameters have gradients
        has_grad = False
        for p in model.parameters():
            if p.grad is not None and p.grad.abs().sum() > 0:
                has_grad = True
                break
        assert has_grad


class TestDiffSTGTrainer:
    """Test DiffSTG trainer."""
    
    @pytest.fixture
    def trainer(self):
        """Create a test trainer."""
        num_nodes = 10
        adj = np.eye(num_nodes)
        
        config = create_diffstg_config(
            num_nodes=num_nodes,
            adj_matrix=adj,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            hidden_dim=32,
            n_diffusion_steps=10,
            device='cpu',
        )
        
        model = DiffSTGWrapper(config)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        return DiffSTGTrainer(
            model=model,
            optimizer=optimizer,
            device='cpu',
        )
    
    def test_train_step(self, trainer):
        """Test training step."""
        batch = {
            'x_cond': torch.randn(2, 12, 10, 1),
            'x_target': torch.randn(2, 12, 10, 1),
        }
        
        metrics = trainer.train_step(batch)
        
        assert 'loss' in metrics
        assert metrics['loss'] > 0
    
    def test_compute_loss(self, trainer):
        """Test loss computation."""
        x_cond = torch.randn(2, 12, 10, 1)
        x_target = torch.randn(2, 12, 10, 1)
        
        metrics = trainer.compute_loss(x_cond, x_target)
        
        assert 'loss' in metrics
        assert torch.isfinite(metrics['loss'])


class TestDiffSTGForecaster:
    """Test DiffSTG forecaster."""
    
    @pytest.fixture
    def forecaster(self):
        """Create a test forecaster."""
        num_nodes = 10
        adj = np.eye(num_nodes)
        
        config = create_diffstg_config(
            num_nodes=num_nodes,
            adj_matrix=adj,
            feat_dim=1,
            t_pred=12,
            t_cond=12,
            hidden_dim=32,
            n_diffusion_steps=10,
            sample_steps=2,
            device='cpu',
        )
        
        model = DiffSTGWrapper(config)
        model.diffstg.set_ddim_sample_steps(2)
        
        return DiffSTGForecaster(model=model, device='cpu')
    
    def test_forecast_shape(self, forecaster):
        """Test forecast output shape."""
        x_cond = torch.randn(2, 12, 10, 1)
        
        pred = forecaster.forecast(x_cond, num_samples=1)
        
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


class TestDiffSTGDiffusion:
    """Test diffusion-specific functionality."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        num_nodes = 10
        adj = np.eye(num_nodes)
        
        config = create_diffstg_config(
            num_nodes=num_nodes,
            adj_matrix=adj,
            n_diffusion_steps=100,
            beta_schedule='quad',
            device='cpu',
        )
        return DiffSTGWrapper(config)
    
    def test_beta_schedule(self, model):
        """Test beta schedule is properly created."""
        diffstg = model.diffstg
        
        # Check beta is monotonically increasing
        assert torch.all(diffstg.beta[1:] >= diffstg.beta[:-1])
        
        # Check alpha_bar is monotonically decreasing
        assert torch.all(diffstg.alpha_bar[1:] <= diffstg.alpha_bar[:-1])
    
    def test_q_xt_x0(self, model):
        """Test forward diffusion sampling."""
        diffstg = model.diffstg
        
        x0 = torch.randn(2, 1, 10, 24)  # DiffSTG format: (B, F, V, T)
        t = torch.tensor([0, 50])  # Different timesteps
        
        xt = diffstg.q_xt_x0(x0, t)
        
        assert xt.shape == x0.shape
        assert not torch.any(torch.isnan(xt))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
