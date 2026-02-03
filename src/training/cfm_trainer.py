"""
Conditional Flow Matching (CFM) trainer for spatial-temporal forecasting.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np


class CFMTrainer:
    """
    Conditional Flow Matching trainer.
    
    Training objective:
        L(θ) = E_{t, x_0, x_1} ||v_θ(x_t, t; x_cond) - (x_1 - x_0)||²
    
    Where:
        - x_0 ~ prior (Gaussian)
        - x_1 ~ data (future observations)
        - x_t = (1-t) * x_0 + t * x_1 (linear interpolation)
        - x_cond = past observations (conditioning)
    """
    def __init__(
        self,
        model: nn.Module,
        prior,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        clip_grad: float = 1.0,
    ):
        """
        Args:
            model: Velocity field model v_θ
            prior: Prior distribution (GaussianPrior or GraphGaussianPrior)
            optimizer: Optimizer
            scheduler: Optional learning rate scheduler
            device: Device
            clip_grad: Gradient clipping value
        """
        self.model = model
        self.prior = prior
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.clip_grad = clip_grad
    
    def compute_loss(
        self,
        x_cond: torch.Tensor,
        x_target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute CFM loss.
        
        Args:
            x_cond: (B, T_cond, N, D) past observations (condition)
            x_target: (B, T_pred, N, D) future observations (target x_1)
            
        Returns:
            dict with 'loss' and other metrics
        """
        B, T_pred, N, D = x_target.shape
        
        # 1. Sample from prior: x_0 ~ γ
        # Check if it's a GraphGaussianPrior (takes separate args) or GaussianPrior (takes shape)
        if hasattr(self.prior, 'num_nodes'):
            # GraphGaussianPrior
            x_0 = self.prior.sample(B, T_pred, D)
        elif hasattr(self.prior, 'sample'):
            # GaussianPrior - takes shape tuple
            x_0 = self.prior.sample(x_target.shape)
        else:
            x_0 = torch.randn_like(x_target)
        
        # 2. Sample flow time: t ~ U[0, 1]
        t = torch.rand(B, device=self.device)
        
        # 3. Linear interpolation: x_t = (1-t) * x_0 + t * x_1
        t_expand = t[:, None, None, None]  # (B, 1, 1, 1)
        x_t = (1 - t_expand) * x_0 + t_expand * x_target
        
        # 4. Target velocity: v* = x_1 - x_0
        v_target = x_target - x_0
        
        # 5. Predicted velocity: v_θ(x_t, t; x_cond)
        v_pred = self.model(x_t, t, x_cond)
        
        # 6. MSE loss
        loss = F.mse_loss(v_pred, v_target)
        
        # Additional metrics
        with torch.no_grad():
            v_pred_norm = v_pred.norm(dim=-1).mean()
            v_target_norm = v_target.norm(dim=-1).mean()
        
        return {
            'loss': loss,
            'v_pred_norm': v_pred_norm,
            'v_target_norm': v_target_norm,
        }
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch: Dictionary with 'x_cond' and 'x_target'
            
        Returns:
            Dictionary of metrics
        """
        self.model.train()
        
        # Move to device
        x_cond = batch['x_cond'].to(self.device)
        x_target = batch['x_target'].to(self.device)
        
        # Forward pass
        self.optimizer.zero_grad()
        metrics = self.compute_loss(x_cond, x_target)
        
        # Backward pass
        metrics['loss'].backward()
        
        # Gradient clipping
        if self.clip_grad > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.clip_grad
            )
            metrics['grad_norm'] = grad_norm
        
        # Optimizer step
        self.optimizer.step()
        
        # Scheduler step (if per-step scheduler)
        if self.scheduler is not None and hasattr(self.scheduler, 'step_batch'):
            self.scheduler.step_batch()
        
        # Convert to float for logging
        return {k: v.item() if torch.is_tensor(v) else v for k, v in metrics.items()}
    
    @torch.no_grad()
    def validate(self, dataloader) -> Dict[str, float]:
        """
        Validate on a dataloader.
        
        Args:
            dataloader: Validation dataloader
            
        Returns:
            Dictionary of averaged metrics
        """
        self.model.eval()
        
        total_metrics = {}
        num_batches = 0
        
        for batch in dataloader:
            x_cond = batch['x_cond'].to(self.device)
            x_target = batch['x_target'].to(self.device)
            
            metrics = self.compute_loss(x_cond, x_target)
            
            for k, v in metrics.items():
                if k not in total_metrics:
                    total_metrics[k] = 0.0
                total_metrics[k] += v.item() if torch.is_tensor(v) else v
            
            num_batches += 1
        
        # Average
        return {k: v / num_batches for k, v in total_metrics.items()}
