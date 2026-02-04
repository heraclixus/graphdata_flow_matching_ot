"""
GASDE Trainer adapted for spatial-temporal forecasting.

This adapts the GASDE (Graph-Aware SDE) approach to our forecasting task.
Instead of unconditional generation, we condition on past observations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional

from .sde import GASDE
from .models import DenoiserGNN, DenoiserMLP, TimeEmbedding


def inv_s_to_t(s_target, S_tot, T, alpha, c_min, iters=2):
    """
    Invert s(t) = c_min*t + (S_tot - c_min*T) * (t/T)^(alpha+1)
    with a few Newton steps.
    """
    t = (s_target / max(float(S_tot), 1e-8)) * T
    for _ in range(iters):
        u = (t / T).clamp(0, 1)
        s_t = c_min * t + (S_tot - c_min * T) * (u ** (alpha + 1.0))
        dsdt = c_min + (S_tot - c_min * T) * (alpha + 1.0) * (u ** alpha) / T
        t = (t - (s_t - s_target) / dsdt).clamp(0, T)
    return t


class ConditionalDenoiserGNN(nn.Module):
    """
    Conditional Denoiser GNN for forecasting.
    
    Takes noisy target x_t and condition x_cond to predict clean target x_0.
    Handles temporal data: (B, T, N, D) format.
    """
    def __init__(
        self,
        S: torch.Tensor,  # Normalized Laplacian
        num_nodes: int,
        feat_dim: int = 1,
        t_pred: int = 12,
        t_cond: int = 12,
        Ks: list = [5, 5, 5],
        t_dim: int = 64,
        C: int = 24,
        activation: str = "silu",
        use_layernorm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.feat_dim = feat_dim
        self.t_pred = t_pred
        self.t_cond = t_cond
        
        # Condition encoder - processes past observations
        self.cond_encoder = nn.Sequential(
            nn.Linear(t_cond * feat_dim, C),
            nn.SiLU(),
            nn.Linear(C, C),
        )
        
        # Time embedding
        self.t_emb = TimeEmbedding(dim=t_dim)
        
        # Input projection: noisy target + condition embedding + time
        self.in_proj = nn.Linear(t_pred * feat_dim + C + t_dim, C)
        
        # Graph layers using S (normalized Laplacian)
        from .models import GraphFilterTap
        if isinstance(Ks, int):
            Ks = [Ks, Ks, Ks]
        
        self.layers = nn.ModuleList()
        for k in Ks:
            self.layers.append(
                GraphFilterTap(S, K=k, C_in=C, C_out=C,
                              activation=activation, use_layernorm=use_layernorm)
            )
        
        # Output projection
        self.out_proj = nn.Linear(C, t_pred * feat_dim)
        self.use_residual = use_residual
        
        # Store S as buffer
        self.register_buffer('S', S)
    
    def forward(self, x_t: torch.Tensor, t: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_t: (B, T_pred, N, D) noisy target
            t: (B,) diffusion time
            x_cond: (B, T_cond, N, D) condition (past observations)
            
        Returns:
            x0_hat: (B, T_pred, N, D) predicted clean target
        """
        B, T_pred, N, D = x_t.shape
        
        # Flatten temporal dimension for each node
        x_t_flat = x_t.permute(0, 2, 1, 3).reshape(B, N, T_pred * D)  # (B, N, T*D)
        x_cond_flat = x_cond.permute(0, 2, 1, 3).reshape(B, N, self.t_cond * D)  # (B, N, T_cond*D)
        
        # Encode condition
        cond_emb = self.cond_encoder(x_cond_flat)  # (B, N, C)
        
        # Time embedding - expand to all nodes
        t_emb = self.t_emb(t)  # (B, t_dim)
        t_emb = t_emb.unsqueeze(1).expand(B, N, -1)  # (B, N, t_dim)
        
        # Concatenate inputs
        h = torch.cat([x_t_flat, cond_emb, t_emb], dim=-1)  # (B, N, T*D + C + t_dim)
        h = self.in_proj(h)  # (B, N, C)
        
        # Graph layers
        for layer in self.layers:
            h = layer(h)  # (B, N, C)
        
        # Output projection
        out = self.out_proj(h)  # (B, N, T*D)
        
        # Reshape back to (B, T, N, D)
        out = out.reshape(B, N, T_pred, D).permute(0, 2, 1, 3)
        
        if self.use_residual:
            return x_t + out
        return out


class GASDETrainer:
    """
    GASDE Trainer for spatial-temporal forecasting.
    
    Training objective: Score matching / Denoising
        L(θ) = E_{t, x_0} ||D_θ(x_t, t; x_cond) - x_0||²
    
    Where:
        - x_0 ~ data (future observations)
        - x_t ~ marginal at time t (from GASDE)
        - x_cond = past observations (conditioning)
    """
    def __init__(
        self,
        model: nn.Module,
        sde: GASDE,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = 'cuda',
        clip_grad: float = 1.0,
        tv_weight: float = 5e-3,
    ):
        """
        Args:
            model: Denoiser model D_θ
            sde: GASDE instance
            optimizer: Optimizer
            scheduler: Optional learning rate scheduler
            device: Device
            clip_grad: Gradient clipping value
            tv_weight: Total variation regularization weight
        """
        self.model = model
        self.sde = sde
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.clip_grad = clip_grad
        self.tv_weight = tv_weight
    
    def compute_loss(
        self,
        x_cond: torch.Tensor,
        x_target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute GASDE denoising loss.
        
        Args:
            x_cond: (B, T_cond, N, D) past observations (condition)
            x_target: (B, T_pred, N, D) future observations (target x_0)
            
        Returns:
            dict with 'loss' and other metrics
        """
        B, T_pred, N, D = x_target.shape
        
        # Flatten to (B, N) for GASDE - treat each (time, feature) as separate "feature"
        # Actually, we'll work in (B, T*N*D) space for the SDE
        x0_flat = x_target.reshape(B, -1)  # (B, T*N*D)
        
        # Sample diffusion time - biased toward later times
        u = torch.rand(B, device=self.device, dtype=x0_flat.dtype).pow(0.65)
        s = u * self.sde.S
        t = inv_s_to_t(s, self.sde.S, self.sde.T, alpha=self.sde.alpha, c_min=self.sde.c_min)
        
        # Get noisy sample x_t from marginal
        # We need to adapt marginal_sampling for our flattened format
        x_t_flat = self._marginal_sampling_flat(x0_flat, t)
        
        # Reshape back for model
        x_t = x_t_flat.reshape(B, T_pred, N, D)
        
        # Predict clean x_0
        x0_hat = self.model(x_t, t, x_cond)
        
        # SNR-aware weight
        c_t = self.sde._c_of_t(t)
        beta = 2.0 * (self.sde.sigma ** 2) * c_t
        w_t = (1.0 / (1.0 + beta)).view(B, 1, 1, 1)  # (B, 1, 1, 1)
        
        # Weighted MSE loss
        res = x0_hat - x_target
        mse = (w_t * (res ** 2)).mean()
        
        # TV regularization (optional, on prediction)
        # Simplified: just use L2 on spatial differences
        tv_loss = torch.tensor(0.0, device=self.device)
        if self.tv_weight > 0:
            # Spatial TV: difference between neighboring nodes
            tv_loss = (x0_hat.diff(dim=2) ** 2).mean()
        
        loss = mse + self.tv_weight * tv_loss
        
        return {
            'loss': loss,
            'mse': mse,
            'tv_loss': tv_loss,
        }
    
    def _marginal_sampling_flat(self, x0_flat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Sample from marginal distribution for flattened data.
        Uses simple Gaussian noise schedule (VP-style) for simplicity.
        """
        B = x0_flat.shape[0]
        
        # Simple VP-style noise schedule
        # alpha_t = exp(-s(t)), so mean = alpha_t * x0, var = 1 - alpha_t^2
        s = self.sde._s_of_t(t)  # (B,)
        alpha_t = torch.exp(-s).view(B, 1)  # (B, 1)
        
        # Variance
        var = 1.0 - alpha_t ** 2
        std = torch.sqrt(var.clamp_min(1e-8))
        
        # Sample
        noise = torch.randn_like(x0_flat)
        x_t = alpha_t * x0_flat + std * noise
        
        return x_t
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Single training step.
        """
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


class GASDEForecaster:
    """
    GASDE Forecaster for inference.
    
    Generates forecasts by running reverse SDE from noise to data.
    """
    def __init__(
        self,
        model: nn.Module,
        sde: GASDE,
        device: str = 'cuda',
        num_steps: int = 100,
    ):
        self.model = model
        self.sde = sde
        self.device = device
        self.num_steps = num_steps
    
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
        B, T_cond, N, D = x_cond.shape
        T_pred = self.model.t_pred
        
        all_samples = []
        
        for _ in range(num_samples):
            # Sample from prior
            x_t = torch.randn(B, T_pred, N, D, device=self.device)
            
            # Reverse diffusion
            dt = -self.sde.T / self.num_steps
            
            for step in range(self.num_steps):
                t_val = self.sde.T - step * abs(dt)
                t = torch.full((B,), t_val, device=self.device)
                
                # Predict x0 from current x_t
                x0_hat = self.model(x_t, t, x_cond)
                
                # Simple DDPM-style update (approximate)
                if step < self.num_steps - 1:
                    # Compute noise level
                    s = self.sde._s_of_t(t)
                    alpha_t = torch.exp(-s).view(B, 1, 1, 1)
                    
                    # Next time
                    t_next = t + dt
                    s_next = self.sde._s_of_t(t_next.clamp(min=0))
                    alpha_next = torch.exp(-s_next).view(B, 1, 1, 1)
                    
                    # Update
                    noise = torch.randn_like(x_t)
                    x_t = alpha_next * x0_hat + torch.sqrt(1 - alpha_next ** 2).clamp_min(1e-8) * noise
                else:
                    x_t = x0_hat
            
            all_samples.append(x_t.unsqueeze(1))
        
        return torch.cat(all_samples, dim=1)
    
    @torch.no_grad()
    def evaluate(
        self,
        x_cond: torch.Tensor,
        x_target: torch.Tensor,
        num_samples: int = 1,
    ) -> Dict[str, float]:
        """
        Evaluate forecasting performance.
        """
        pred = self.forecast(x_cond, num_samples=num_samples)
        pred_mean = pred.mean(dim=1)  # (B, T, N, D)
        
        mae = (pred_mean - x_target).abs().mean().item()
        rmse = ((pred_mean - x_target) ** 2).mean().sqrt().item()
        mape = ((pred_mean - x_target).abs() / (x_target.abs() + 1e-5)).mean().item() * 100
        
        return {'mae': mae, 'rmse': rmse, 'mape': mape}
