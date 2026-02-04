"""
Training script for Conditional Flow Matching on traffic forecasting.

Supports:
- CFM (Conditional Flow Matching) with various velocity fields (GNN, MLP, Cheb)
- GASDE (Graph-Aware SDE) baseline
- DiffSTG (DDPM-style diffusion) baseline
"""
import os
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from src.data import load_traffic_data, compute_laplacian
from src.models import ConditionalVelocityGNN, ConditionalVelocityMLP, ConditionalVelocityCheb
from src.priors import GaussianPrior, GraphGaussianPrior
from src.training import CFMTrainer
from src.inference import FlowForecaster

# GASDE baseline imports
try:
    from baselines.gasde import GASDE, DenoiserGNN
    from baselines.gasde.trainer import ConditionalDenoiserGNN, GASDETrainer, GASDEForecaster
    GASDE_AVAILABLE = True
except ImportError:
    GASDE_AVAILABLE = False

# DiffSTG baseline imports
try:
    from baselines.diffstg.trainer import (
        DiffSTGWrapper, DiffSTGTrainer, DiffSTGForecaster, create_diffstg_config
    )
    DIFFSTG_AVAILABLE = True
except ImportError as e:
    DIFFSTG_AVAILABLE = False
    print(f"DiffSTG not available: {e}")


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_checkpoint(checkpoint_path: str, device: str = 'cpu') -> dict:
    """
    Load checkpoint with compatibility for different PyTorch versions.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load to
        
    Returns:
        Checkpoint dictionary
    """
    try:
        # Try with weights_only=False for compatibility (PyTorch 2.6+)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        # Older PyTorch versions don't have weights_only argument
        checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def create_model(config: dict, num_nodes: int, device: str) -> nn.Module:
    """Create velocity field model."""
    model_type = config['model'].get('type', 'gnn')
    
    if model_type == 'gnn':
        model = ConditionalVelocityGNN(
            feat_dim=config['model']['feat_dim'],
            hidden_dim=config['model']['hidden_dim'],
            num_layers=config['model']['num_layers'],
            time_embed_dim=config['model']['time_embed_dim'],
            t_pred=config['model']['t_pred'],
        )
    elif model_type == 'mlp':
        model = ConditionalVelocityMLP(
            feat_dim=config['model']['feat_dim'],
            hidden_dim=config['model']['hidden_dim'],
            num_layers=config['model']['num_layers'],
            time_embed_dim=config['model']['time_embed_dim'],
            t_pred=config['model']['t_pred'],
            num_nodes=num_nodes,
            use_node_embed=config['model'].get('use_node_embed', False),
        )
    elif model_type == 'cheb':
        model = ConditionalVelocityCheb(
            feat_dim=config['model']['feat_dim'],
            hidden_dim=config['model']['hidden_dim'],
            num_layers=config['model']['num_layers'],
            time_embed_dim=config['model']['time_embed_dim'],
            t_pred=config['model']['t_pred'],
            K=config['model'].get('cheb_order', 3),  # Chebyshev polynomial order
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model.to(device)


def create_gasde_model(config: dict, adj_matrix: np.ndarray, num_nodes: int, device: str):
    """Create GASDE denoiser model and SDE."""
    if not GASDE_AVAILABLE:
        raise ImportError("GASDE not available. Check baselines/gasde/ installation.")
    
    # Compute normalized Laplacian
    laplacian_norm = compute_laplacian(adj_matrix, normalized=True)
    L_norm = torch.tensor(laplacian_norm, dtype=torch.float32, device=device)
    
    # Add regularization: L_gamma = L + gamma * I
    gasde_config = config.get('gasde', {})
    gamma = gasde_config.get('gamma', 0.8)
    L_gamma = L_norm + gamma * torch.eye(num_nodes, device=device)
    
    # Create SDE
    sde = GASDE(
        L_gamma=L_gamma,
        S=gasde_config.get('S', 7.0),
        sigma=gasde_config.get('sigma', 1.0),
        T=gasde_config.get('T', 1.0),
        alpha=gasde_config.get('alpha', 4.0),
        c_min=gasde_config.get('c_min', 0.1),
        device=device,
    )
    
    # Create conditional denoiser model
    model = ConditionalDenoiserGNN(
        S=L_norm,
        num_nodes=num_nodes,
        feat_dim=config['model']['feat_dim'],
        t_pred=config['model']['t_pred'],
        t_cond=config['model'].get('t_cond', 12),
        Ks=gasde_config.get('Ks', [5, 5, 5]),
        t_dim=config['model'].get('time_embed_dim', 64),
        C=config['model'].get('hidden_dim', 24),
        activation="silu",
        use_layernorm=True,
        use_residual=True,
    ).to(device)
    
    return model, sde


def create_prior(config: dict, adj_matrix: np.ndarray, device: str):
    """Create prior distribution."""
    prior_type = config['prior']['type']
    
    if prior_type == 'gaussian':
        return GaussianPrior(device=device)
    
    elif prior_type == 'graph_gaussian':
        # Compute Laplacian from adjacency
        laplacian = compute_laplacian(adj_matrix, normalized=True)
        laplacian_tensor = torch.tensor(laplacian, dtype=torch.float32)
        
        return GraphGaussianPrior(
            laplacian=laplacian_tensor,
            alpha=config['prior']['alpha'],
            s=config['prior']['s'],
            temporal_correlation=config['prior'].get('temporal_correlation', 0.0),
            device=device,
        )
    else:
        raise ValueError(f"Unknown prior type: {prior_type}")


def create_scheduler(optimizer, config: dict, steps_per_epoch: int):
    """Create learning rate scheduler."""
    sched_config = config['training'].get('scheduler', None)
    if sched_config is None:
        return None
    
    sched_type = sched_config.get('type', 'cosine')
    warmup_epochs = sched_config.get('warmup_epochs', 0)
    min_lr = sched_config.get('min_lr', 0.0)
    
    total_steps = config['training']['epochs'] * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    
    if sched_type == 'cosine':
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            else:
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                return min_lr / config['training']['learning_rate'] + \
                       (1 - min_lr / config['training']['learning_rate']) * \
                       0.5 * (1 + np.cos(np.pi * progress))
        
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    return None


def train_gasde(config: dict, train_loader, val_loader, test_loader,
                adj_matrix, scaler, device: str):
    """
    Training function for GASDE baseline.
    
    GASDE uses score matching / denoising approach instead of flow matching.
    """
    if not GASDE_AVAILABLE:
        raise ImportError("GASDE not available. Install dependencies in baselines/gasde/")
    
    print("\n" + "="*50)
    print("Training GASDE Baseline")
    print("="*50)
    
    num_nodes = adj_matrix.shape[0]
    
    # Create GASDE model and SDE
    print("\nCreating GASDE model...")
    model, sde = create_gasde_model(config, adj_matrix, num_nodes, device)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )
    
    # Create scheduler
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    
    # Create trainer
    gasde_config = config.get('gasde', {})
    trainer = GASDETrainer(
        model=model,
        sde=sde,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        clip_grad=config['training']['clip_grad'],
        tv_weight=gasde_config.get('tv_weight', 5e-3),
    )
    
    # Create checkpoint directory
    ckpt_dir = config['logging']['checkpoint_dir']
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Training loop
    print("\nStarting GASDE training...")
    best_val_loss = float('inf')
    
    for epoch in range(config['training']['epochs']):
        # Train
        model.train()
        train_metrics = {'loss': 0.0}
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}")
        for batch in pbar:
            metrics = trainer.train_step(batch)
            
            train_metrics['loss'] += metrics['loss']
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
            })
        
        train_metrics['loss'] /= num_batches
        
        # Validate
        if (epoch + 1) % config['logging']['val_every'] == 0:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    x_cond = batch['x_cond'].to(device)
                    x_target = batch['x_target'].to(device)
                    metrics = trainer.compute_loss(x_cond, x_target)
                    val_loss += metrics['loss'].item()
                    val_batches += 1
            
            val_loss /= val_batches
            
            print(f"\nEpoch {epoch+1}: "
                  f"Train Loss = {train_metrics['loss']:.4f}, "
                  f"Val Loss = {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': best_val_loss,
                    'config': config,
                }, os.path.join(ckpt_dir, 'best_model.pt'))
                print(f"  -> Saved best model (val_loss = {best_val_loss:.4f})")
        
        # Save checkpoint periodically
        if (epoch + 1) % config['logging']['save_every'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
            }, os.path.join(ckpt_dir, f'checkpoint_epoch_{epoch+1}.pt'))
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final Evaluation")
    print("="*50)
    
    # Load best model
    best_ckpt = load_checkpoint(os.path.join(ckpt_dir, 'best_model.pt'), device)
    model.load_state_dict(best_ckpt['model_state_dict'])
    model.eval()
    
    # Create forecaster
    forecaster = GASDEForecaster(
        model=model,
        sde=sde,
        device=device,
        num_steps=config['inference']['num_steps'],
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    all_preds = []
    all_targets = []
    
    for batch in tqdm(test_loader, desc="Testing"):
        x_cond = batch['x_cond'].to(device)
        x_target = batch['x_target'].to(device)
        
        pred = forecaster.forecast(x_cond, num_samples=config['inference'].get('num_samples', 1))
        pred_mean = pred.mean(dim=1)  # Average over samples
        
        all_preds.append(pred_mean.cpu())
        all_targets.append(x_target.cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Inverse transform
    all_preds_original = scaler.inverse_transform(all_preds.numpy())
    all_targets_original = scaler.inverse_transform(all_targets.numpy())
    
    # Compute metrics
    mae = np.abs(all_preds_original - all_targets_original).mean()
    rmse = np.sqrt(((all_preds_original - all_targets_original) ** 2).mean())
    mape = np.abs((all_preds_original - all_targets_original) / (all_targets_original + 1e-5)).mean() * 100
    
    print(f"\nTest Results (GASDE):")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAPE: {mape:.2f}%")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
    }


def train_diffstg(config: dict, train_loader, val_loader, test_loader,
                  adj_matrix, scaler, device: str):
    """
    Training function for DiffSTG baseline.
    
    DiffSTG uses DDPM-style diffusion with U-Net denoiser.
    """
    if not DIFFSTG_AVAILABLE:
        raise ImportError("DiffSTG not available. Install easydict: pip install easydict")
    
    print("\n" + "="*50)
    print("Training DiffSTG Baseline")
    print("="*50)
    
    num_nodes = adj_matrix.shape[0]
    
    # Create DiffSTG config
    diffstg_cfg = config.get('diffstg', {})
    diffstg_config = create_diffstg_config(
        num_nodes=num_nodes,
        adj_matrix=adj_matrix,
        feat_dim=config['model']['feat_dim'],
        t_pred=config['model']['t_pred'],
        t_cond=config['model'].get('t_cond', 12),
        hidden_dim=config['model'].get('hidden_dim', 64),
        n_diffusion_steps=diffstg_cfg.get('n_diffusion_steps', 100),
        sample_steps=diffstg_cfg.get('sample_steps', 10),
        beta_schedule=diffstg_cfg.get('beta_schedule', 'quad'),
        beta_start=diffstg_cfg.get('beta_start', 0.0001),
        beta_end=diffstg_cfg.get('beta_end', 0.02),
        device=device,
    )
    
    # Create model
    print("\nCreating DiffSTG model...")
    model = DiffSTGWrapper(diffstg_config).to(device)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )
    
    # Create scheduler
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    
    # Create trainer
    trainer = DiffSTGTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        clip_grad=config['training']['clip_grad'],
    )
    
    # Create checkpoint directory
    ckpt_dir = config['logging']['checkpoint_dir']
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Training loop
    print("\nStarting DiffSTG training...")
    best_val_loss = float('inf')
    
    for epoch in range(config['training']['epochs']):
        # Train
        model.train()
        train_metrics = {'loss': 0.0}
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}")
        for batch in pbar:
            metrics = trainer.train_step(batch)
            
            train_metrics['loss'] += metrics['loss']
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
            })
        
        train_metrics['loss'] /= num_batches
        
        # Validate
        if (epoch + 1) % config['logging']['val_every'] == 0:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    x_cond = batch['x_cond'].to(device)
                    x_target = batch['x_target'].to(device)
                    metrics = trainer.compute_loss(x_cond, x_target)
                    val_loss += metrics['loss'].item()
                    val_batches += 1
            
            val_loss /= val_batches
            
            print(f"\nEpoch {epoch+1}: "
                  f"Train Loss = {train_metrics['loss']:.4f}, "
                  f"Val Loss = {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': best_val_loss,
                    'config': config,
                }, os.path.join(ckpt_dir, 'best_model.pt'))
                print(f"  -> Saved best model (val_loss = {best_val_loss:.4f})")
        
        # Save checkpoint periodically
        if (epoch + 1) % config['logging']['save_every'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
            }, os.path.join(ckpt_dir, f'checkpoint_epoch_{epoch+1}.pt'))
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final Evaluation")
    print("="*50)
    
    # Load best model
    best_ckpt = load_checkpoint(os.path.join(ckpt_dir, 'best_model.pt'), device)
    model.load_state_dict(best_ckpt['model_state_dict'])
    model.eval()
    
    # Create forecaster
    forecaster = DiffSTGForecaster(model=model, device=device)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    all_preds = []
    all_targets = []
    
    for batch in tqdm(test_loader, desc="Testing"):
        x_cond = batch['x_cond'].to(device)
        x_target = batch['x_target'].to(device)
        
        pred = forecaster.forecast(x_cond, num_samples=config['inference'].get('num_samples', 1))
        pred_mean = pred.mean(dim=1)  # Average over samples
        
        all_preds.append(pred_mean.cpu())
        all_targets.append(x_target.cpu())
    
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Inverse transform
    all_preds_original = scaler.inverse_transform(all_preds.numpy())
    all_targets_original = scaler.inverse_transform(all_targets.numpy())
    
    # Compute metrics
    mae = np.abs(all_preds_original - all_targets_original).mean()
    rmse = np.sqrt(((all_preds_original - all_targets_original) ** 2).mean())
    mape = np.abs((all_preds_original - all_targets_original) / (all_targets_original + 1e-5)).mean() * 100
    
    print(f"\nTest Results (DiffSTG):")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAPE: {mape:.2f}%")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
    }


def train(config: dict):
    """Main training function for CFM models."""
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Device
    device = config.get('device', 'cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    
    # Load data
    print("\nLoading data...")
    train_dataset, val_dataset, test_dataset, scaler, adj_matrix = load_traffic_data(
        data_dir=config['data']['data_dir'],
        dataset=config['data']['dataset'],
        normalize=config['data']['normalize'],
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
    )
    
    # Check if using GASDE baseline
    model_type = config['model'].get('type', 'gnn')
    
    if model_type == 'gasde':
        # Use GASDE baseline
        return train_gasde(config, train_loader, val_loader, test_loader, 
                          adj_matrix, scaler, device)
    
    if model_type == 'diffstg':
        # Use DiffSTG baseline
        return train_diffstg(config, train_loader, val_loader, test_loader,
                            adj_matrix, scaler, device)
    
    # Create CFM model
    print("\nCreating model...")
    num_nodes = train_dataset.num_nodes
    model = create_model(config, num_nodes, device)
    
    # Set adjacency matrix
    adj_tensor = torch.tensor(adj_matrix, dtype=torch.float32, device=device)
    model.set_adjacency(adj_tensor)
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Create prior
    print("\nCreating prior...")
    prior = create_prior(config, adj_matrix, device)
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
    )
    
    # Create scheduler
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    
    # Create trainer with optional OT coupling
    ot_config = config.get('ot', {})
    trainer = CFMTrainer(
        model=model,
        prior=prior,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        clip_grad=config['training']['clip_grad'],
        ot_type=ot_config.get('type', 'independent'),
        sigma=ot_config.get('sigma', 0.0),
    )
    
    # Create checkpoint directory
    ckpt_dir = config['logging']['checkpoint_dir']
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')
    
    for epoch in range(config['training']['epochs']):
        # Train
        model.train()
        train_metrics = {'loss': 0.0}
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}")
        for batch in pbar:
            metrics = trainer.train_step(batch)
            
            train_metrics['loss'] += metrics['loss']
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
            })
            
            # Step scheduler
            if scheduler is not None:
                scheduler.step()
        
        train_metrics['loss'] /= num_batches
        
        # Validate
        if (epoch + 1) % config['logging']['val_every'] == 0:
            val_metrics = trainer.validate(val_loader)
            
            print(f"\nEpoch {epoch+1}: "
                  f"Train Loss = {train_metrics['loss']:.4f}, "
                  f"Val Loss = {val_metrics['loss']:.4f}")
            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'config': config,
                }, os.path.join(ckpt_dir, 'best_model.pt'))
                print(f"  -> Saved best model (val_loss = {best_val_loss:.4f})")
        
        # Save checkpoint periodically
        if (epoch + 1) % config['logging']['save_every'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config,
            }, os.path.join(ckpt_dir, f'checkpoint_epoch_{epoch+1}.pt'))
    
    # Final evaluation
    print("\n" + "=" * 50)
    print("Final Evaluation on Test Set")
    print("=" * 50)
    
    # Load best model
    best_ckpt = load_checkpoint(os.path.join(ckpt_dir, 'best_model.pt'), device=device)
    model.load_state_dict(best_ckpt['model_state_dict'])
    
    # Create forecaster
    forecaster = FlowForecaster(
        model=model,
        prior=prior,
        device=device,
        num_steps=config['inference']['num_steps'],
        solver=config['inference']['solver'],
    )
    
    # Evaluate (probabilistic)
    print("\nRunning probabilistic evaluation (this may take a while)...")
    test_metrics = forecaster.evaluate_probabilistic(
        test_loader, 
        scaler=scaler,
        num_samples=config['inference'].get('num_samples', 10),
    )
    
    print("\n" + "-" * 40)
    print("Deterministic Metrics:")
    print("-" * 40)
    print(f"  MAE: {test_metrics['MAE']:.4f}")
    print(f"  RMSE: {test_metrics['RMSE']:.4f}")
    print(f"  MAPE: {test_metrics['MAPE']:.2f}%")
    print(f"\n  Per-horizon MAE:")
    print(f"    @15min (3): {test_metrics['MAE@3']:.4f}")
    print(f"    @30min (6): {test_metrics['MAE@6']:.4f}")
    print(f"    @60min (12): {test_metrics['MAE@12']:.4f}")
    
    print("\n" + "-" * 40)
    print("Probabilistic Metrics:")
    print("-" * 40)
    print(f"  CRPS: {test_metrics['CRPS']:.4f}")
    print(f"\n  Quantile Losses:")
    print(f"    QL_10: {test_metrics['QL_10']:.4f}")
    print(f"    QL_50: {test_metrics['QL_50']:.4f}")
    print(f"    QL_90: {test_metrics['QL_90']:.4f}")
    print(f"\n  Calibration (actual coverage):")
    print(f"    50% interval: {test_metrics['Calib_50']*100:.1f}%")
    print(f"    80% interval: {test_metrics['Calib_80']*100:.1f}%")
    print(f"    90% interval: {test_metrics['Calib_90']*100:.1f}%")
    print(f"\n  Sharpness (interval width):")
    print(f"    50% interval: {test_metrics['Sharpness_50']:.4f}")
    print(f"    90% interval: {test_metrics['Sharpness_90']:.4f}")
    print(f"\n  Sample Std: {test_metrics['Sample_Std']:.4f}")
    
    return model, test_metrics


def evaluate_only(config: dict, checkpoint_path: str):
    """
    Load a saved checkpoint and run evaluation only.
    
    Args:
        config: Configuration dictionary
        checkpoint_path: Path to checkpoint file
    """
    # Set seed
    set_seed(config.get('seed', 42))
    
    # Device
    device = config.get('device', 'cuda')
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")
    
    # Load data
    print("\nLoading data...")
    train_dataset, val_dataset, test_dataset, scaler, adj_matrix = load_traffic_data(
        data_dir=config['data']['data_dir'],
        dataset=config['data']['dataset'],
        normalize=config['data']['normalize'],
    )
    
    # Create test dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
    )
    
    # Create model
    print("\nCreating model...")
    num_nodes = train_dataset.num_nodes
    model = create_model(config, num_nodes, device)
    
    # Set adjacency matrix
    adj_tensor = torch.tensor(adj_matrix, dtype=torch.float32, device=device)
    model.set_adjacency(adj_tensor)
    
    # Load checkpoint
    print("\nLoading checkpoint...")
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Print checkpoint info
    if 'epoch' in checkpoint:
        print(f"  Checkpoint from epoch: {checkpoint['epoch'] + 1}")
    if 'val_loss' in checkpoint:
        print(f"  Validation loss: {checkpoint['val_loss']:.4f}")
    
    # Print model info
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {num_params:,}")
    
    # Create prior
    print("\nCreating prior...")
    prior = create_prior(config, adj_matrix, device)
    
    # Create forecaster
    forecaster = FlowForecaster(
        model=model,
        prior=prior,
        device=device,
        num_steps=config['inference']['num_steps'],
        solver=config['inference']['solver'],
    )
    
    # Evaluate
    print("\n" + "=" * 50)
    print("Evaluation on Test Set")
    print("=" * 50)
    
    print("\nRunning probabilistic evaluation (this may take a while)...")
    test_metrics = forecaster.evaluate_probabilistic(
        test_loader, 
        scaler=scaler,
        num_samples=config['inference'].get('num_samples', 10),
    )
    
    print("\n" + "-" * 40)
    print("Deterministic Metrics:")
    print("-" * 40)
    print(f"  MAE: {test_metrics['MAE']:.4f}")
    print(f"  RMSE: {test_metrics['RMSE']:.4f}")
    print(f"  MAPE: {test_metrics['MAPE']:.2f}%")
    print(f"\n  Per-horizon MAE:")
    print(f"    @15min (3): {test_metrics['MAE@3']:.4f}")
    print(f"    @30min (6): {test_metrics['MAE@6']:.4f}")
    print(f"    @60min (12): {test_metrics['MAE@12']:.4f}")
    
    print("\n" + "-" * 40)
    print("Probabilistic Metrics:")
    print("-" * 40)
    print(f"  CRPS: {test_metrics['CRPS']:.4f}")
    print(f"\n  Quantile Losses:")
    print(f"    QL_10: {test_metrics['QL_10']:.4f}")
    print(f"    QL_50: {test_metrics['QL_50']:.4f}")
    print(f"    QL_90: {test_metrics['QL_90']:.4f}")
    print(f"\n  Calibration (actual coverage):")
    print(f"    50% interval: {test_metrics['Calib_50']*100:.1f}%")
    print(f"    80% interval: {test_metrics['Calib_80']*100:.1f}%")
    print(f"    90% interval: {test_metrics['Calib_90']*100:.1f}%")
    print(f"\n  Sharpness (interval width):")
    print(f"    50% interval: {test_metrics['Sharpness_50']:.4f}")
    print(f"    90% interval: {test_metrics['Sharpness_90']:.4f}")
    print(f"\n  Sample Std: {test_metrics['Sample_Std']:.4f}")
    
    return model, test_metrics


def main():
    parser = argparse.ArgumentParser(description='Train/Evaluate CFM for traffic forecasting')
    parser.add_argument('--config', type=str, default='configs/metr_la_gaussian.yaml',
                        help='Path to config file')
    parser.add_argument('--device', type=str, default=None,
                        help='Override device (cuda/cpu)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--eval_only', action='store_true',
                        help='Run evaluation only (requires --checkpoint)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint for evaluation')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line args
    if args.device is not None:
        config['device'] = args.device
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    
    # Run evaluation only or training
    if args.eval_only:
        if args.checkpoint is None:
            # Try to find best_model.pt in checkpoint_dir
            ckpt_dir = config['logging']['checkpoint_dir']
            default_ckpt = os.path.join(ckpt_dir, 'best_model.pt')
            if os.path.exists(default_ckpt):
                args.checkpoint = default_ckpt
                print(f"Using default checkpoint: {default_ckpt}")
            else:
                raise ValueError("--eval_only requires --checkpoint or a valid checkpoint in checkpoint_dir")
        
        evaluate_only(config, args.checkpoint)
    else:
        train(config)


if __name__ == '__main__':
    main()
