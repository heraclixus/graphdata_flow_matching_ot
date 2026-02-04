"""
Unit tests for CFM trainer.
"""
import pytest
import torch
import sys
sys.path.insert(0, '.')

from src.training.cfm_trainer import CFMTrainer, create_flow_matcher
from src.priors.gaussian_prior import GaussianPrior, GraphGaussianPrior
from src.models.velocity_gnn import ConditionalVelocityGNN


class TestFlowMatcher:
    """Test flow matcher factory function."""
    
    def test_independent_matcher(self):
        """Test creating independent (no OT) flow matcher."""
        fm = create_flow_matcher('independent', sigma=0.0)
        assert fm is not None
        assert fm.__class__.__name__ == 'ConditionalFlowMatcher'
    
    def test_exact_ot_matcher(self):
        """Test creating exact OT flow matcher."""
        fm = create_flow_matcher('exact', sigma=0.0)
        assert fm is not None
        assert fm.__class__.__name__ == 'ExactOptimalTransportConditionalFlowMatcher'
    
    def test_schrodinger_matcher(self):
        """Test creating Schrödinger Bridge flow matcher."""
        fm = create_flow_matcher('schrodinger', sigma=0.1)
        assert fm is not None
        assert fm.__class__.__name__ == 'SchrodingerBridgeConditionalFlowMatcher'
    
    def test_sinkhorn_matcher(self):
        """Test creating Sinkhorn flow matcher."""
        fm = create_flow_matcher('sinkhorn', sigma=0.1)
        assert fm is not None
        assert fm.__class__.__name__ == 'SchrodingerBridgeConditionalFlowMatcher'
    
    def test_invalid_type_raises(self):
        """Test that invalid OT type raises error."""
        with pytest.raises(ValueError):
            create_flow_matcher('invalid_type', sigma=0.0)


class TestFlowMatcherSampling:
    """Test flow matcher sampling methods."""
    
    def test_independent_sampling(self):
        """Test independent coupling sampling."""
        fm = create_flow_matcher('independent', sigma=0.0)
        
        x0 = torch.randn(8, 64)
        x1 = torch.randn(8, 64)
        
        t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1)
        
        assert t.shape == (8,)
        assert xt.shape == (8, 64)
        assert ut.shape == (8, 64)
        
        # t should be in [0, 1]
        assert torch.all(t >= 0) and torch.all(t <= 1)
    
    def test_ot_sampling(self):
        """Test OT coupling sampling."""
        fm = create_flow_matcher('exact', sigma=0.0)
        
        x0 = torch.randn(8, 64)
        x1 = torch.randn(8, 64)
        
        t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1)
        
        assert t.shape == (8,)
        assert xt.shape == (8, 64)
        assert ut.shape == (8, 64)
    
    def test_interpolation_correctness(self):
        """Test that interpolation is correct at t=0 and t=1."""
        fm = create_flow_matcher('independent', sigma=0.0)
        
        x0 = torch.randn(4, 32)
        x1 = torch.randn(4, 32)
        
        # At t=0, xt should be close to x0
        t_zero = torch.zeros(4)
        xt_0 = fm.sample_xt(x0, x1, t_zero, torch.zeros_like(x0))
        assert torch.allclose(xt_0, x0, atol=1e-5)
        
        # At t=1, xt should be close to x1
        t_one = torch.ones(4)
        xt_1 = fm.sample_xt(x0, x1, t_one, torch.zeros_like(x0))
        assert torch.allclose(xt_1, x1, atol=1e-5)


class TestCFMTrainer:
    """Test CFM trainer."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        model = ConditionalVelocityGNN(
            feat_dim=1,
            hidden_dim=16,
            num_layers=2,
            time_embed_dim=8,
            t_pred=12
        )
        adj = torch.eye(10)
        model.set_adjacency(adj)
        return model
    
    @pytest.fixture
    def trainer_independent(self, model):
        """Create trainer with independent coupling."""
        prior = GaussianPrior(device='cpu')
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        return CFMTrainer(
            model=model,
            prior=prior,
            optimizer=optimizer,
            device='cpu',
            ot_type='independent',
            sigma=0.0
        )
    
    @pytest.fixture
    def trainer_ot(self, model):
        """Create trainer with OT coupling."""
        prior = GaussianPrior(device='cpu')
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        return CFMTrainer(
            model=model,
            prior=prior,
            optimizer=optimizer,
            device='cpu',
            ot_type='exact',
            sigma=0.0
        )
    
    def test_compute_loss_independent(self, trainer_independent):
        """Test loss computation with independent coupling."""
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        metrics = trainer_independent.compute_loss(x_cond, x_target)
        
        assert 'loss' in metrics
        assert metrics['loss'].item() > 0
        assert torch.isfinite(metrics['loss'])
    
    def test_compute_loss_ot(self, trainer_ot):
        """Test loss computation with OT coupling."""
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        metrics = trainer_ot.compute_loss(x_cond, x_target)
        
        assert 'loss' in metrics
        assert metrics['loss'].item() > 0
        assert torch.isfinite(metrics['loss'])
    
    def test_training_step(self, trainer_independent):
        """Test a single training step."""
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        # Create batch dict as expected by train_step
        batch = {'x_cond': x_cond, 'x_target': x_target}
        
        # Training step
        trainer_independent.model.train()
        metrics = trainer_independent.train_step(batch)
        
        assert 'loss' in metrics
    
    def test_validation_loss(self, trainer_independent):
        """Test validation (no gradients, no optimizer step)."""
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        trainer_independent.model.eval()
        
        # Use compute_loss for validation
        with torch.no_grad():
            metrics = trainer_independent.compute_loss(x_cond, x_target)
        
        assert 'loss' in metrics
        assert torch.isfinite(metrics['loss'])


class TestCFMTrainerWithGraphPrior:
    """Test CFM trainer with graph Gaussian prior."""
    
    def test_trainer_with_graph_prior(self):
        """Test that trainer works with graph Gaussian prior."""
        # Create model
        model = ConditionalVelocityGNN(
            feat_dim=1, hidden_dim=16, num_layers=2,
            time_embed_dim=8, t_pred=12
        )
        adj = torch.eye(10)
        model.set_adjacency(adj)
        
        # Create graph prior
        L = torch.eye(10)  # Simple Laplacian
        prior = GraphGaussianPrior(L, alpha=1.0, s=1.0, device='cpu')
        
        # Create trainer
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        trainer = CFMTrainer(
            model=model,
            prior=prior,
            optimizer=optimizer,
            device='cpu',
            ot_type='independent',
            sigma=0.0
        )
        
        # Test loss computation
        x_cond = torch.randn(4, 12, 10, 1)
        x_target = torch.randn(4, 12, 10, 1)
        
        metrics = trainer.compute_loss(x_cond, x_target)
        
        assert 'loss' in metrics
        assert torch.isfinite(metrics['loss'])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
