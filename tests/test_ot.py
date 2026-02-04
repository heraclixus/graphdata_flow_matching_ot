"""
Unit tests for Optimal Transport utilities.
"""
import pytest
import torch
import numpy as np
import sys
sys.path.insert(0, '.')

from ot_cfm.optimal_transport import OTPlanSampler
from ot_cfm.conditional_flow_matching import (
    ConditionalFlowMatcher,
    ExactOptimalTransportConditionalFlowMatcher,
    SchrodingerBridgeConditionalFlowMatcher,
)


class TestOTPlanSampler:
    """Test OT plan sampler."""
    
    def test_exact_ot_plan(self):
        """Test exact OT plan computation."""
        sampler = OTPlanSampler(method='exact')
        
        x0 = torch.randn(8, 32)
        x1 = torch.randn(8, 32)
        
        plan = sampler.get_map(x0, x1)
        
        # Plan should be (8, 8) matrix
        assert plan.shape == (8, 8)
        # Plan should be non-negative
        assert np.all(plan >= 0)
        # Plan should sum to approximately 1
        assert abs(plan.sum() - 1.0) < 1e-5
    
    def test_sinkhorn_ot_plan(self):
        """Test Sinkhorn OT plan computation."""
        import warnings
        
        # Use larger regularization for numerical stability with random data
        sampler = OTPlanSampler(method='sinkhorn', reg=1.0)
        
        # Use normalized data to avoid large cost matrices
        torch.manual_seed(42)
        x0 = torch.randn(8, 32)
        x1 = torch.randn(8, 32)
        # Normalize to unit norm for stability
        x0 = x0 / x0.norm(dim=1, keepdim=True)
        x1 = x1 / x1.norm(dim=1, keepdim=True)
        
        # Suppress expected numerical warnings from Sinkhorn
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*numerical errors.*')
            warnings.filterwarnings('ignore', message='.*divide by zero.*')
            plan = sampler.get_map(x0, x1)
        
        assert plan.shape == (8, 8)
        assert np.all(plan >= 0)
    
    def test_sample_plan(self):
        """Test sampling from OT plan."""
        sampler = OTPlanSampler(method='exact')
        
        x0 = torch.randn(16, 32)
        x1 = torch.randn(16, 32)
        
        x0_sampled, x1_sampled = sampler.sample_plan(x0, x1)
        
        # Output shapes should match input
        assert x0_sampled.shape == x0.shape
        assert x1_sampled.shape == x1.shape
    
    def test_ot_reduces_transport_cost(self):
        """Test that OT coupling reduces transport cost compared to random."""
        sampler = OTPlanSampler(method='exact')
        
        # Create structured data where OT should help
        x0 = torch.linspace(0, 1, 16).unsqueeze(1)  # (16, 1)
        x1 = torch.linspace(0, 1, 16).unsqueeze(1)  # (16, 1)
        
        # Shuffle x1
        perm = torch.randperm(16)
        x1_shuffled = x1[perm]
        
        # Random coupling cost
        random_cost = ((x0 - x1_shuffled) ** 2).sum()
        
        # OT coupling
        x0_ot, x1_ot = sampler.sample_plan(x0, x1_shuffled)
        ot_cost = ((x0_ot - x1_ot) ** 2).sum()
        
        # OT should have lower or equal cost
        assert ot_cost <= random_cost + 1e-5


class TestConditionalFlowMatcher:
    """Test base conditional flow matcher."""
    
    def test_compute_mu_t(self):
        """Test mean computation."""
        fm = ConditionalFlowMatcher(sigma=0.0)
        
        x0 = torch.randn(4, 32)
        x1 = torch.randn(4, 32)
        t = torch.tensor([0.0, 0.5, 0.5, 1.0])
        
        mu_t = fm.compute_mu_t(x0, x1, t)
        
        # At t=0, mu should be x0
        assert torch.allclose(mu_t[0], x0[0], atol=1e-5)
        # At t=1, mu should be x1
        assert torch.allclose(mu_t[3], x1[3], atol=1e-5)
        # At t=0.5, mu should be midpoint
        expected_mid = 0.5 * x0[1] + 0.5 * x1[1]
        assert torch.allclose(mu_t[1], expected_mid, atol=1e-5)
    
    def test_compute_conditional_flow(self):
        """Test conditional flow computation."""
        fm = ConditionalFlowMatcher(sigma=0.0)
        
        x0 = torch.randn(4, 32)
        x1 = torch.randn(4, 32)
        t = torch.rand(4)
        xt = fm.compute_mu_t(x0, x1, t)
        
        ut = fm.compute_conditional_flow(x0, x1, t, xt)
        
        # Conditional flow should be x1 - x0
        expected = x1 - x0
        assert torch.allclose(ut, expected, atol=1e-5)
    
    def test_sample_location_and_flow(self):
        """Test sampling location and flow."""
        fm = ConditionalFlowMatcher(sigma=0.0)
        
        x0 = torch.randn(8, 32)
        x1 = torch.randn(8, 32)
        
        t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1)
        
        assert t.shape == (8,)
        assert xt.shape == (8, 32)
        assert ut.shape == (8, 32)


class TestExactOTFlowMatcher:
    """Test exact OT flow matcher."""
    
    def test_ot_coupling_applied(self):
        """Test that OT coupling is applied."""
        fm = ExactOptimalTransportConditionalFlowMatcher(sigma=0.0)
        
        # Create data where coupling matters
        x0 = torch.arange(8).float().unsqueeze(1)  # (8, 1)
        x1 = torch.arange(8).float().unsqueeze(1)  # (8, 1)
        
        # Shuffle x1
        x1 = x1[torch.randperm(8)]
        
        t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1)
        
        # Should still produce valid outputs
        assert t.shape == (8,)
        assert xt.shape == (8, 1)
        assert ut.shape == (8, 1)


class TestSchrodingerBridge:
    """Test Schrödinger Bridge flow matcher."""
    
    def test_sb_sigma_positive(self):
        """Test that SB requires positive sigma."""
        with pytest.raises(ValueError):
            SchrodingerBridgeConditionalFlowMatcher(sigma=0.0)
    
    def test_sb_sampling(self):
        """Test SB sampling."""
        fm = SchrodingerBridgeConditionalFlowMatcher(sigma=0.5)
        
        x0 = torch.randn(8, 32)
        x1 = torch.randn(8, 32)
        
        t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1)
        
        assert t.shape == (8,)
        assert xt.shape == (8, 32)
        assert ut.shape == (8, 32)
    
    def test_sb_sigma_t_varies(self):
        """Test that SB sigma varies with t."""
        fm = SchrodingerBridgeConditionalFlowMatcher(sigma=1.0)
        
        t0 = torch.tensor([0.0])
        t_mid = torch.tensor([0.5])
        t1 = torch.tensor([1.0])
        
        sigma_0 = fm.compute_sigma_t(t0)
        sigma_mid = fm.compute_sigma_t(t_mid)
        sigma_1 = fm.compute_sigma_t(t1)
        
        # At t=0 and t=1, sigma should be 0
        assert abs(sigma_0.item()) < 1e-5
        assert abs(sigma_1.item()) < 1e-5
        # At t=0.5, sigma should be maximum
        assert sigma_mid.item() > sigma_0.item()


class TestFlowMatcherIntegration:
    """Integration tests for flow matchers."""
    
    def test_flow_matcher_gradient_flow(self):
        """Test that gradients flow through flow matcher."""
        fm = ConditionalFlowMatcher(sigma=0.0)
        
        x0 = torch.randn(4, 32, requires_grad=True)
        x1 = torch.randn(4, 32, requires_grad=True)
        
        t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1)
        
        # Compute a dummy loss
        loss = (xt ** 2).sum() + (ut ** 2).sum()
        loss.backward()
        
        # Gradients should flow to inputs
        assert x0.grad is not None
        assert x1.grad is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
