"""
Unit tests for velocity field models.
"""
import pytest
import torch
import sys
sys.path.insert(0, '.')

from src.models.velocity_gnn import ConditionalVelocityGNN
from src.models.velocity_mlp import ConditionalVelocityMLP
from src.models.velocity_cheb import ConditionalVelocityCheb
from src.models.time_embedding import SinusoidalTimeEmbedding


class TestTimeEmbedding:
    """Test sinusoidal time embedding."""
    
    def test_embedding_shape(self):
        """Test output shape matches expected dimensions."""
        embed_dim = 32
        batch_size = 8
        
        embedding = SinusoidalTimeEmbedding(embed_dim)
        t = torch.rand(batch_size)
        
        out = embedding(t)
        
        assert out.shape == (batch_size, embed_dim)
    
    def test_embedding_different_times(self):
        """Test that different times produce different embeddings."""
        embedding = SinusoidalTimeEmbedding(32)
        
        t1 = torch.tensor([0.0])
        t2 = torch.tensor([0.5])
        t3 = torch.tensor([1.0])
        
        e1 = embedding(t1)
        e2 = embedding(t2)
        e3 = embedding(t3)
        
        # Embeddings should be different for different times
        assert not torch.allclose(e1, e2)
        assert not torch.allclose(e2, e3)
        assert not torch.allclose(e1, e3)
    
    def test_embedding_reproducibility(self):
        """Test that same time produces same embedding."""
        embedding = SinusoidalTimeEmbedding(32)
        
        t = torch.tensor([0.3])
        e1 = embedding(t)
        e2 = embedding(t)
        
        assert torch.allclose(e1, e2)


class TestConditionalVelocityGNN:
    """Test GNN-based velocity field."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        model = ConditionalVelocityGNN(
            feat_dim=1,
            hidden_dim=32,
            num_layers=2,
            time_embed_dim=16,
            t_pred=12
        )
        # Set dummy adjacency
        adj = torch.eye(10) + 0.1 * torch.randn(10, 10)
        adj = (adj + adj.T) / 2  # Symmetrize
        adj = adj.clamp(min=0)
        model.set_adjacency(adj)
        return model
    
    def test_forward_shape(self, model):
        """Test output shape matches input shape."""
        batch_size = 4
        t_pred = 12
        num_nodes = 10
        feat_dim = 1
        
        x_t = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        t = torch.rand(batch_size)
        x_cond = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        
        v = model(x_t, t, x_cond)
        
        assert v.shape == x_t.shape
    
    def test_different_times_different_output(self, model):
        """Test that different flow times produce different velocities."""
        torch.manual_seed(123)  # Fix seed for reproducibility
        x_t = torch.randn(2, 12, 10, 1)
        x_cond = torch.randn(2, 12, 10, 1)
        
        t1 = torch.tensor([0.0, 0.0])  # Use extreme times
        t2 = torch.tensor([1.0, 1.0])
        
        v1 = model(x_t, t1, x_cond)
        v2 = model(x_t, t2, x_cond)
        
        # Check that outputs are different (use larger tolerance since 
        # time embedding effect can be small with random weights)
        # The key is that they should NOT be exactly identical
        assert not torch.allclose(v1, v2, atol=1e-6)
    
    def test_gradient_flow(self, model):
        """Test that gradients flow through the model."""
        x_t = torch.randn(2, 12, 10, 1, requires_grad=True)
        t = torch.rand(2)
        x_cond = torch.randn(2, 12, 10, 1)
        
        v = model(x_t, t, x_cond)
        loss = v.sum()
        loss.backward()
        
        assert x_t.grad is not None
        assert not torch.all(x_t.grad == 0)


class TestConditionalVelocityMLP:
    """Test MLP-based velocity field."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        return ConditionalVelocityMLP(
            num_nodes=10,
            feat_dim=1,
            hidden_dim=32,
            num_layers=2,
            time_embed_dim=16,
            t_pred=12,
            use_node_embed=True
        )
    
    def test_forward_shape(self, model):
        """Test output shape matches input shape."""
        batch_size = 4
        t_pred = 12
        num_nodes = 10
        feat_dim = 1
        
        x_t = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        t = torch.rand(batch_size)
        x_cond = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        
        v = model(x_t, t, x_cond)
        
        assert v.shape == x_t.shape
    
    def test_no_adjacency_needed(self, model):
        """Test that MLP doesn't require adjacency matrix."""
        x_t = torch.randn(2, 12, 10, 1)
        t = torch.rand(2)
        x_cond = torch.randn(2, 12, 10, 1)
        
        # Should work without setting adjacency
        v = model(x_t, t, x_cond)
        assert v.shape == x_t.shape
    
    def test_node_embeddings(self, model):
        """Test that node embeddings are learned."""
        assert hasattr(model, 'node_embed')
        assert model.node_embed is not None


class TestConditionalVelocityCheb:
    """Test Chebyshev GNN-based velocity field."""
    
    @pytest.fixture
    def model(self):
        """Create a test model."""
        model = ConditionalVelocityCheb(
            feat_dim=1,
            hidden_dim=32,
            num_layers=2,
            time_embed_dim=16,
            t_pred=12,
            K=3  # Chebyshev order
        )
        # Set adjacency and compute Laplacian
        adj = torch.eye(10) + 0.1 * torch.randn(10, 10)
        adj = (adj + adj.T) / 2
        adj = adj.clamp(min=0)
        model.set_adjacency(adj)
        return model
    
    def test_forward_shape(self, model):
        """Test output shape matches input shape."""
        batch_size = 4
        t_pred = 12
        num_nodes = 10
        feat_dim = 1
        
        x_t = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        t = torch.rand(batch_size)
        x_cond = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        
        v = model(x_t, t, x_cond)
        
        assert v.shape == x_t.shape
    
    def test_scaled_laplacian(self, model):
        """Test that scaled Laplacian is computed correctly."""
        assert hasattr(model, 'L_scaled')
        L = model.L_scaled
        
        # Scaled Laplacian eigenvalues should be in [-1, 1]
        eigvals = torch.linalg.eigvalsh(L)
        assert eigvals.min() >= -1.1  # Some numerical tolerance
        assert eigvals.max() <= 1.1
    
    def test_chebyshev_order(self, model):
        """Test Chebyshev polynomial order."""
        # Check that weights exist for each polynomial order
        for block in model.st_blocks:
            assert block.cheb_conv.K == 3
            assert len(block.cheb_conv.weights) == 3


class TestModelConsistency:
    """Test consistency across different model types."""
    
    def test_all_models_same_output_shape(self):
        """Test that all models produce same output shape."""
        batch_size = 2
        t_pred = 12
        num_nodes = 10
        feat_dim = 1
        
        x_t = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        t = torch.rand(batch_size)
        x_cond = torch.randn(batch_size, t_pred, num_nodes, feat_dim)
        
        # Create models
        gnn = ConditionalVelocityGNN(
            feat_dim=1, hidden_dim=32, num_layers=2,
            time_embed_dim=16, t_pred=12
        )
        mlp = ConditionalVelocityMLP(
            num_nodes=10, feat_dim=1, hidden_dim=32,
            num_layers=2, time_embed_dim=16, t_pred=12
        )
        cheb = ConditionalVelocityCheb(
            feat_dim=1, hidden_dim=32, num_layers=2,
            time_embed_dim=16, t_pred=12, K=3
        )
        
        # Set adjacency for models that need it
        adj = torch.eye(num_nodes)
        gnn.set_adjacency(adj)
        cheb.set_adjacency(adj)
        
        # All should produce same output shape
        v_gnn = gnn(x_t, t, x_cond)
        v_mlp = mlp(x_t, t, x_cond)
        v_cheb = cheb(x_t, t, x_cond)
        
        assert v_gnn.shape == x_t.shape
        assert v_mlp.shape == x_t.shape
        assert v_cheb.shape == x_t.shape


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
