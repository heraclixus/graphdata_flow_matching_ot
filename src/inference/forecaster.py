"""
Forecasting via conditional flow matching.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict
from tqdm import tqdm


class FlowForecaster:
    """
    Generate forecasts by integrating the learned flow ODE.
    
    Given past observations x_cond, generate future predictions by:
    1. Sample x_0 from prior
    2. Integrate ODE: dx/dt = v_θ(x, t; x_cond) from t=0 to t=1
    3. Return x_1 as prediction
    """
    def __init__(
        self,
        model: nn.Module,
        prior,
        device: str = 'cuda',
        num_steps: int = 100,
        solver: str = 'euler',
    ):
        """
        Args:
            model: Trained velocity field
            prior: Prior distribution
            device: Device
            num_steps: Number of ODE integration steps
            solver: ODE solver ('euler', 'midpoint', 'rk4')
        """
        self.model = model
        self.prior = prior
        self.device = device
        self.num_steps = num_steps
        self.solver = solver
    
    @torch.no_grad()
    def forecast(
        self,
        x_cond: torch.Tensor,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """
        Generate forecasts given past observations.
        
        Args:
            x_cond: (B, T_cond, N, D) past observations
            num_samples: Number of samples to generate per input
            
        Returns:
            x_pred: (B, num_samples, T_pred, N, D) predictions
        """
        self.model.eval()
        
        B, T_cond, N, D = x_cond.shape
        T_pred = self.model.t_pred
        
        x_cond = x_cond.to(self.device)
        
        all_samples = []
        
        for _ in range(num_samples):
            # Sample from prior
            # Check if it's a GraphGaussianPrior (takes separate args) or GaussianPrior (takes shape)
            if hasattr(self.prior, 'num_nodes'):
                # GraphGaussianPrior
                x = self.prior.sample(B, T_pred, D)
            elif hasattr(self.prior, 'sample'):
                # GaussianPrior - takes shape tuple
                x = self.prior.sample((B, T_pred, N, D))
            else:
                x = torch.randn(B, T_pred, N, D, device=self.device)
            
            # Integrate ODE from t=0 to t=1
            x = self._integrate_ode(x, x_cond)
            
            all_samples.append(x)
        
        # Stack samples: (B, num_samples, T_pred, N, D)
        x_pred = torch.stack(all_samples, dim=1)
        
        return x_pred
    
    def _integrate_ode(
        self,
        x: torch.Tensor,
        x_cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        Integrate ODE using specified solver.
        
        Args:
            x: (B, T_pred, N, D) initial state (from prior)
            x_cond: (B, T_cond, N, D) conditioning
            
        Returns:
            x: (B, T_pred, N, D) final state
        """
        dt = 1.0 / self.num_steps
        B = x.shape[0]
        
        for step in range(self.num_steps):
            t = step * dt
            t_tensor = torch.full((B,), t, device=self.device)
            
            if self.solver == 'euler':
                # Euler: x_{n+1} = x_n + dt * v(x_n, t_n)
                v = self.model(x, t_tensor, x_cond)
                x = x + dt * v
                
            elif self.solver == 'midpoint':
                # Midpoint: x_{n+1} = x_n + dt * v(x_n + 0.5*dt*v(x_n, t_n), t_n + 0.5*dt)
                v1 = self.model(x, t_tensor, x_cond)
                x_mid = x + 0.5 * dt * v1
                t_mid = torch.full((B,), t + 0.5 * dt, device=self.device)
                v2 = self.model(x_mid, t_mid, x_cond)
                x = x + dt * v2
                
            elif self.solver == 'rk4':
                # RK4
                t1 = t_tensor
                t2 = torch.full((B,), t + 0.5 * dt, device=self.device)
                t3 = t2
                t4 = torch.full((B,), t + dt, device=self.device)
                
                k1 = self.model(x, t1, x_cond)
                k2 = self.model(x + 0.5 * dt * k1, t2, x_cond)
                k3 = self.model(x + 0.5 * dt * k2, t3, x_cond)
                k4 = self.model(x + dt * k3, t4, x_cond)
                
                x = x + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            
            else:
                raise ValueError(f"Unknown solver: {self.solver}")
        
        return x
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader,
        scaler=None,
        num_samples: int = 1,
    ) -> Dict[str, float]:
        """
        Evaluate forecasting performance.
        
        Args:
            dataloader: Test dataloader
            scaler: Optional scaler for inverse transform
            num_samples: Number of samples for probabilistic evaluation
            
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        all_preds = []
        all_targets = []
        
        for batch in tqdm(dataloader, desc="Evaluating"):
            x_cond = batch['x_cond'].to(self.device)
            x_target = batch['x_target'].to(self.device)
            
            # Generate predictions
            x_pred = self.forecast(x_cond, num_samples=num_samples)
            
            # Use mean prediction for metrics
            x_pred_mean = x_pred.mean(dim=1)  # (B, T_pred, N, D)
            
            all_preds.append(x_pred_mean.cpu())
            all_targets.append(x_target.cpu())
        
        # Concatenate
        preds = torch.cat(all_preds, dim=0)  # (N_total, T_pred, N, D)
        targets = torch.cat(all_targets, dim=0)
        
        # Inverse transform if scaler provided
        if scaler is not None:
            preds_np = scaler.inverse_transform(preds[..., 0].numpy())
            targets_np = scaler.inverse_transform(targets[..., 0].numpy())
            preds = torch.tensor(preds_np).unsqueeze(-1)
            targets = torch.tensor(targets_np).unsqueeze(-1)
        
        # Compute metrics
        metrics = self._compute_metrics(preds, targets)
        
        return metrics
    
    def _compute_metrics(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute forecasting metrics.
        
        Args:
            preds: (N, T, num_nodes, D) predictions (mean)
            targets: (N, T, num_nodes, D) ground truth
            
        Returns:
            Dictionary of metrics
        """
        # MAE
        mae = (preds - targets).abs().mean().item()
        
        # RMSE
        rmse = ((preds - targets) ** 2).mean().sqrt().item()
        
        # MAPE (avoid division by zero)
        mask = targets.abs() > 1e-5
        mape = ((preds - targets).abs() / (targets.abs() + 1e-5))[mask].mean().item() * 100
        
        # Per-horizon metrics
        horizon_mae = []
        horizon_rmse = []
        for h in range(preds.shape[1]):
            h_mae = (preds[:, h] - targets[:, h]).abs().mean().item()
            h_rmse = ((preds[:, h] - targets[:, h]) ** 2).mean().sqrt().item()
            horizon_mae.append(h_mae)
            horizon_rmse.append(h_rmse)
        
        return {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'MAE@3': horizon_mae[2] if len(horizon_mae) > 2 else horizon_mae[-1],
            'MAE@6': horizon_mae[5] if len(horizon_mae) > 5 else horizon_mae[-1],
            'MAE@12': horizon_mae[-1],
            'RMSE@3': horizon_rmse[2] if len(horizon_rmse) > 2 else horizon_rmse[-1],
            'RMSE@6': horizon_rmse[5] if len(horizon_rmse) > 5 else horizon_rmse[-1],
            'RMSE@12': horizon_rmse[-1],
        }
    
    def _compute_probabilistic_metrics(
        self,
        samples: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Compute probabilistic forecasting metrics.
        
        Args:
            samples: (N, num_samples, T, num_nodes, D) multiple samples per input
            targets: (N, T, num_nodes, D) ground truth
            
        Returns:
            Dictionary of probabilistic metrics
        """
        N, S, T, num_nodes, D = samples.shape
        
        # Expand targets for comparison: (N, 1, T, num_nodes, D)
        targets_exp = targets.unsqueeze(1)
        
        # === CRPS (Continuous Ranked Probability Score) ===
        # CRPS = E|X - y| - 0.5 * E|X - X'|
        # where X, X' are independent samples from the forecast distribution
        
        # E|X - y|: average absolute error across samples
        abs_error = (samples - targets_exp).abs().mean(dim=1)  # (N, T, num_nodes, D)
        term1 = abs_error.mean()
        
        # E|X - X'|: average pairwise difference between samples
        if S > 1:
            # Compute pairwise differences efficiently
            samples_i = samples.unsqueeze(2)  # (N, S, 1, T, num_nodes, D)
            samples_j = samples.unsqueeze(1)  # (N, 1, S, T, num_nodes, D)
            pairwise_diff = (samples_i - samples_j).abs()  # (N, S, S, T, num_nodes, D)
            # Average over pairs (exclude diagonal)
            mask = ~torch.eye(S, dtype=torch.bool, device=samples.device)
            term2 = pairwise_diff[:, mask].mean() / 2
        else:
            term2 = 0.0
        
        crps = (term1 - term2).item()
        
        # === Quantile Losses ===
        quantiles = [0.1, 0.5, 0.9]
        quantile_losses = {}
        
        for q in quantiles:
            # Get quantile prediction
            q_pred = torch.quantile(samples, q, dim=1)  # (N, T, num_nodes, D)
            
            # Quantile loss (pinball loss)
            error = targets - q_pred
            q_loss = torch.where(
                error >= 0,
                q * error,
                (q - 1) * error
            ).mean().item()
            
            quantile_losses[f'QL_{int(q*100)}'] = q_loss
        
        # === Calibration ===
        # Check if true value falls within prediction intervals
        calibration = {}
        for coverage in [0.5, 0.8, 0.9]:
            lower_q = (1 - coverage) / 2
            upper_q = 1 - lower_q
            
            lower = torch.quantile(samples, lower_q, dim=1)
            upper = torch.quantile(samples, upper_q, dim=1)
            
            # Fraction of targets within [lower, upper]
            in_interval = ((targets >= lower) & (targets <= upper)).float().mean().item()
            calibration[f'Calib_{int(coverage*100)}'] = in_interval
        
        # === Sharpness ===
        # Average width of prediction intervals
        lower_10 = torch.quantile(samples, 0.1, dim=1)
        upper_90 = torch.quantile(samples, 0.9, dim=1)
        sharpness_90 = (upper_90 - lower_10).mean().item()
        
        lower_25 = torch.quantile(samples, 0.25, dim=1)
        upper_75 = torch.quantile(samples, 0.75, dim=1)
        sharpness_50 = (upper_75 - lower_25).mean().item()
        
        # === Sample Standard Deviation ===
        sample_std = samples.std(dim=1).mean().item()
        
        return {
            'CRPS': crps,
            **quantile_losses,
            **calibration,
            'Sharpness_90': sharpness_90,
            'Sharpness_50': sharpness_50,
            'Sample_Std': sample_std,
        }
    
    @torch.no_grad()
    def evaluate_probabilistic(
        self,
        dataloader,
        scaler=None,
        num_samples: int = 20,
    ) -> Dict[str, float]:
        """
        Full probabilistic evaluation with multiple samples.
        
        Args:
            dataloader: Test dataloader
            scaler: Optional scaler for inverse transform
            num_samples: Number of samples for probabilistic metrics
            
        Returns:
            Dictionary of all metrics (deterministic + probabilistic)
        """
        self.model.eval()
        
        all_samples = []
        all_targets = []
        
        for batch in tqdm(dataloader, desc="Probabilistic Evaluation"):
            x_cond = batch['x_cond'].to(self.device)
            x_target = batch['x_target'].to(self.device)
            
            # Generate multiple samples
            samples = self.forecast(x_cond, num_samples=num_samples)  # (B, S, T, N, D)
            
            all_samples.append(samples.cpu())
            all_targets.append(x_target.cpu())
        
        # Concatenate
        samples = torch.cat(all_samples, dim=0)  # (N_total, S, T, N, D)
        targets = torch.cat(all_targets, dim=0)  # (N_total, T, N, D)
        
        # Inverse transform if scaler provided
        if scaler is not None:
            # Transform samples
            N_total, S, T, num_nodes, D = samples.shape
            samples_flat = samples[..., 0].reshape(-1)
            samples_flat = torch.tensor(scaler.inverse_transform(samples_flat.numpy()))
            samples = samples_flat.reshape(N_total, S, T, num_nodes, 1)
            
            # Transform targets
            targets_flat = targets[..., 0].reshape(-1)
            targets_flat = torch.tensor(scaler.inverse_transform(targets_flat.numpy()))
            targets = targets_flat.reshape(N_total, T, num_nodes, 1)
        
        # Compute deterministic metrics (using mean prediction)
        mean_pred = samples.mean(dim=1)
        det_metrics = self._compute_metrics(mean_pred, targets)
        
        # Compute probabilistic metrics
        prob_metrics = self._compute_probabilistic_metrics(samples, targets)
        
        return {**det_metrics, **prob_metrics}
