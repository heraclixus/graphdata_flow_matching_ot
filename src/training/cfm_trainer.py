"""
Conditional Flow Matching (CFM) trainer for spatial-temporal forecasting.

Supports:
- Independent coupling (standard CFM)
- Optimal Transport coupling (OT-CFM)
- Schrödinger Bridge (SB-CFM)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np


def create_flow_matcher(ot_type: str = 'independent', sigma: float = 0.0):
    """
    Create a flow matcher with the specified coupling type.
    
    Args:
        ot_type: Type of coupling
            - 'independent': Standard independent coupling
            - 'exact': Exact OT coupling
            - 'sinkhorn': Sinkhorn (entropic) OT coupling
            - 'schrodinger': Schrödinger Bridge with entropic OT
        sigma: Noise level for the probability path
        
    Returns:
        Flow matcher instance
    """
    if ot_type == 'independent':
        from ot_cfm.conditional_flow_matching import ConditionalFlowMatcher
        return ConditionalFlowMatcher(sigma=sigma)
    elif ot_type == 'exact':
        from ot_cfm.conditional_flow_matching import ExactOptimalTransportConditionalFlowMatcher
        return ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)
    elif ot_type == 'sinkhorn':
        # Use Schrödinger Bridge with sinkhorn method
        from ot_cfm.conditional_flow_matching import SchrodingerBridgeConditionalFlowMatcher
        return SchrodingerBridgeConditionalFlowMatcher(sigma=max(sigma, 0.1), ot_method='sinkhorn')
    elif ot_type == 'schrodinger':
        from ot_cfm.conditional_flow_matching import SchrodingerBridgeConditionalFlowMatcher
        return SchrodingerBridgeConditionalFlowMatcher(sigma=max(sigma, 0.1), ot_method='exact')
    else:
        raise ValueError(f"Unknown OT type: {ot_type}")


class CFMTrainer:
    """
    Conditional Flow Matching trainer.
    
    Training objective:
        L(θ) = E_{t, x_0, x_1} ||v_θ(x_t, t; x_cond) - u_t||²
    
    Where:
        - x_0 ~ prior (Gaussian)
        - x_1 ~ data (future observations)
        - (x_0, x_1) coupled via independent or OT coupling
        - x_t and u_t depend on the flow matching variant
        - x_cond = past observations (conditioning)
    
    Supports:
        - Independent coupling (standard CFM)
        - Exact OT coupling (OT-CFM)
        - Schrödinger Bridge (SB-CFM)
    """
    def __init__(
        self,
        model: nn.Module,
        prior,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        clip_grad: float = 1.0,
        ot_type: str = 'independent',
        sigma: float = 0.0,
    ):
        """
        Args:
            model: Velocity field model v_θ
            prior: Prior distribution (GaussianPrior or GraphGaussianPrior)
            optimizer: Optimizer
            scheduler: Optional learning rate scheduler
            device: Device
            clip_grad: Gradient clipping value
            ot_type: Type of coupling ('independent', 'exact', 'sinkhorn', 'schrodinger')
            sigma: Noise level for probability path (used in some variants)
        """
        self.model = model
        self.prior = prior
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.clip_grad = clip_grad
        self.ot_type = ot_type
        self.sigma = sigma
        
        # Create flow matcher for OT coupling
        self.flow_matcher = create_flow_matcher(ot_type, sigma)
        self.use_ot = ot_type != 'independent'
        
        if self.use_ot:
            print(f"  Using OT coupling: {ot_type}")
    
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
        if hasattr(self.prior, 'num_nodes'):
            # GraphGaussianPrior
            x_0 = self.prior.sample(B, T_pred, D)
        elif hasattr(self.prior, 'sample'):
            # GaussianPrior - takes shape tuple
            x_0 = self.prior.sample(x_target.shape)
        else:
            x_0 = torch.randn_like(x_target)
        
        # Flatten for OT computation: (B, T*N*D)
        x_0_flat = x_0.reshape(B, -1)
        x_1_flat = x_target.reshape(B, -1)
        
        # 2. Use flow matcher to get coupled samples, interpolation, and target velocity
        t, x_t_flat, v_target_flat = self.flow_matcher.sample_location_and_conditional_flow(
            x_0_flat, x_1_flat
        )
        
        # Reshape back: (B, T, N, D)
        x_t = x_t_flat.reshape(B, T_pred, N, D)
        v_target = v_target_flat.reshape(B, T_pred, N, D)
        
        # 3. Predicted velocity: v_θ(x_t, t; x_cond)
        v_pred = self.model(x_t, t, x_cond)
        
        # 4. MSE loss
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
