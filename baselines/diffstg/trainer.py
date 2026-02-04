"""
DiffSTG Trainer adapted for our training pipeline.

Adapts DiffSTG to work with our data format and training loop.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional
from easydict import EasyDict

from .model import DiffSTG
from .graph_algo import asym_adj


def create_diffstg_config(
    num_nodes: int,
    adj_matrix: np.ndarray,
    feat_dim: int = 1,
    t_pred: int = 12,
    t_cond: int = 12,
    hidden_dim: int = 64,
    n_diffusion_steps: int = 100,
    sample_steps: int = 10,
    beta_schedule: str = 'quad',
    beta_start: float = 0.0001,
    beta_end: float = 0.02,
    device: str = 'cuda',
) -> EasyDict:
    """
    Create DiffSTG config from our parameters.
    
    Args:
        num_nodes: Number of graph nodes
        adj_matrix: Adjacency matrix (N, N)
        feat_dim: Feature dimension
        t_pred: Prediction horizon
        t_cond: Conditioning horizon
        hidden_dim: Hidden dimension
        n_diffusion_steps: Number of diffusion steps
        sample_steps: Number of sampling steps (for DDIM)
        beta_schedule: Beta schedule type ('uniform' or 'quad')
        beta_start: Starting beta
        beta_end: Ending beta
        device: Device
        
    Returns:
        EasyDict config for DiffSTG
    """
    config = EasyDict()
    
    # Diffusion parameters
    config.N = n_diffusion_steps
    config.sample_steps = sample_steps
    config.sample_strategy = 'ddim_multi'
    config.beta_schedule = beta_schedule
    config.beta_start = beta_start
    config.beta_end = beta_end
    
    # Model parameters
    config.epsilon_theta = 'UGnet'
    config.d_h = hidden_dim  # Hidden dimension
    config.F = feat_dim  # Feature dimension
    config.V = num_nodes  # Number of nodes
    config.T_h = t_cond  # History length
    config.T_p = t_pred  # Prediction length
    
    # U-Net parameters
    config.channel_multipliers = [1, 2]  # Channel multipliers for U-Net
    config.n_blocks = 2  # Number of residual blocks per resolution
    
    # Graph
    config.A = adj_matrix
    config.supports_len = 2  # Will be set by UGnet
    
    config.device = device
    
    return config


class DiffSTGWrapper(nn.Module):
    """
    Wrapper around DiffSTG to adapt to our data format.
    
    Our format: (B, T, N, D)
    DiffSTG format: (B, F, V, T)
    """
    def __init__(self, config: EasyDict):
        super().__init__()
        self.config = config
        self.diffstg = DiffSTG(config)
        self.t_cond = config.T_h
        self.t_pred = config.T_p
    
    def _convert_to_diffstg_format(self, x: torch.Tensor) -> torch.Tensor:
        """Convert from (B, T, N, D) to (B, D, N, T)."""
        return x.permute(0, 3, 2, 1)
    
    def _convert_from_diffstg_format(self, x: torch.Tensor) -> torch.Tensor:
        """Convert from (B, D, N, T) to (B, T, N, D)."""
        return x.permute(0, 3, 2, 1)
    
    def forward(self, x_cond: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """
        Generate forecasts.
        
        Args:
            x_cond: (B, T_cond, N, D) conditioning input
            n_samples: Number of samples to generate
            
        Returns:
            predictions: (B, n_samples, T_pred, N, D)
        """
        # Convert to DiffSTG format
        x_cond_diffstg = self._convert_to_diffstg_format(x_cond)  # (B, D, N, T_cond)
        
        # Create condition tuple (x_masked, pos_w, pos_d)
        # For forecasting, we pad with zeros for the prediction part
        B, D, N, T_cond = x_cond_diffstg.shape
        T_pred = self.t_pred
        
        # Create masked input: concat condition with zeros for prediction
        x_masked = torch.cat([
            x_cond_diffstg,
            torch.zeros(B, D, N, T_pred, device=x_cond.device, dtype=x_cond.dtype)
        ], dim=-1)  # (B, D, N, T_cond + T_pred)
        
        # Dummy positional embeddings (not used in basic version)
        pos_w = None
        pos_d = None
        
        c = (x_masked, pos_w, pos_d)
        
        # Generate samples
        samples = self.diffstg.evaluate(c, n_samples=n_samples)  # (B, n_samples, D, N, T_total)
        
        # Extract prediction part and convert back
        samples = samples[..., T_cond:]  # (B, n_samples, D, N, T_pred)
        
        # Convert to our format: (B, n_samples, T_pred, N, D)
        samples = samples.permute(0, 1, 4, 3, 2)
        
        return samples
    
    def compute_loss(self, x_cond: torch.Tensor, x_target: torch.Tensor) -> torch.Tensor:
        """
        Compute diffusion loss.
        
        Args:
            x_cond: (B, T_cond, N, D) conditioning input
            x_target: (B, T_pred, N, D) target
            
        Returns:
            loss: scalar tensor
        """
        # Convert to DiffSTG format
        x_cond_diffstg = self._convert_to_diffstg_format(x_cond)  # (B, D, N, T_cond)
        x_target_diffstg = self._convert_to_diffstg_format(x_target)  # (B, D, N, T_pred)
        
        # Create x0 (full sequence including condition and target)
        # Note: DiffSTG denoises the full sequence
        x0 = torch.cat([x_cond_diffstg, x_target_diffstg], dim=-1)  # (B, D, N, T_total)
        
        # Create condition
        B, D, N, T_total = x0.shape
        x_masked = x0.clone()
        # Mask out prediction part (set to zero to indicate what needs to be predicted)
        x_masked[..., self.t_cond:] = 0
        
        c = (x_masked, None, None)
        
        # Compute loss
        loss = self.diffstg.loss(x0, c)
        
        return loss


class DiffSTGTrainer:
    """
    DiffSTG Trainer for spatial-temporal forecasting.
    """
    def __init__(
        self,
        model: DiffSTGWrapper,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        clip_grad: float = 1.0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.clip_grad = clip_grad
    
    def compute_loss(
        self,
        x_cond: torch.Tensor,
        x_target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute loss."""
        loss = self.model.compute_loss(x_cond, x_target)
        return {'loss': loss}
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        self.model.train()
        
        x_cond = batch['x_cond'].to(self.device)
        x_target = batch['x_target'].to(self.device)
        
        # Compute loss
        metrics = self.compute_loss(x_cond, x_target)
        loss = metrics['loss']
        
        # Backward
        self.optimizer.zero_grad()
        loss.backward()
        
        # Clip gradients
        if self.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
        
        # Update
        self.optimizer.step()
        
        if self.scheduler is not None:
            self.scheduler.step()
        
        return {k: v.item() if torch.is_tensor(v) else v for k, v in metrics.items()}


class DiffSTGForecaster:
    """
    DiffSTG Forecaster for inference.
    """
    def __init__(
        self,
        model: DiffSTGWrapper,
        device: str = 'cuda',
    ):
        self.model = model
        self.device = device
    
    @torch.no_grad()
    def forecast(
        self,
        x_cond: torch.Tensor,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """
        Generate forecasts.
        
        Args:
            x_cond: (B, T_cond, N, D) past observations
            num_samples: Number of samples per input
            
        Returns:
            x_pred: (B, num_samples, T_pred, N, D) predictions
        """
        self.model.eval()
        x_cond = x_cond.to(self.device)
        return self.model(x_cond, n_samples=num_samples)
    
    @torch.no_grad()
    def evaluate(
        self,
        x_cond: torch.Tensor,
        x_target: torch.Tensor,
        num_samples: int = 1,
    ) -> Dict[str, float]:
        """Evaluate forecasting performance."""
        pred = self.forecast(x_cond, num_samples=num_samples)
        pred_mean = pred.mean(dim=1)  # (B, T, N, D)
        
        x_target = x_target.to(self.device)
        
        mae = (pred_mean - x_target).abs().mean().item()
        rmse = ((pred_mean - x_target) ** 2).mean().sqrt().item()
        mape = ((pred_mean - x_target).abs() / (x_target.abs() + 1e-5)).mean().item() * 100
        
        return {'mae': mae, 'rmse': rmse, 'mape': mape}
