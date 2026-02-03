#!/bin/bash
# Run full ablation study: (Prior, Velocity Field) combinations
#
# Ablation Matrix:
# ┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
# │                 │   MLP Velocity  │   GNN Velocity  │  Cheb Velocity  │
# ├─────────────────┼─────────────────┼─────────────────┼─────────────────┤
# │ Gaussian Prior  │ gaussian_mlp    │ gaussian_gnn    │ gaussian_cheb   │
# │ Graph Prior     │ graph_gauss_mlp │ graph_gauss_gnn │ graph_gauss_cheb│
# └─────────────────┴─────────────────┴─────────────────┴─────────────────┘
#
# Velocity Field Types:
# - MLP: No graph structure (baseline)
# - GNN: Simple graph convolution (1-hop, A @ X @ W)
# - Cheb: Chebyshev spectral convolution (K-hop, Σₖ Tₖ(L) X Wₖ)

set -e

echo "=========================================="
echo "Full Ablation Study: Prior x Velocity"
echo "=========================================="

# ============================================
# METR-LA Dataset
# ============================================
echo ""
echo "============================================"
echo "METR-LA Dataset (6 experiments)"
echo "============================================"

echo ""
echo ">>> [1/6] METR-LA: Gaussian Prior + MLP (baseline)"
python train.py --config configs/metr_la_gaussian_mlp.yaml

echo ""
echo ">>> [2/6] METR-LA: Gaussian Prior + GNN"
python train.py --config configs/metr_la_gaussian_gnn.yaml

echo ""
echo ">>> [3/6] METR-LA: Gaussian Prior + Cheb"
python train.py --config configs/metr_la_gaussian_cheb.yaml

echo ""
echo ">>> [4/6] METR-LA: Graph Gaussian Prior + MLP"
python train.py --config configs/metr_la_graph_gaussian_mlp.yaml

echo ""
echo ">>> [5/6] METR-LA: Graph Gaussian Prior + GNN"
python train.py --config configs/metr_la_graph_gaussian_gnn.yaml

echo ""
echo ">>> [6/6] METR-LA: Graph Gaussian Prior + Cheb"
python train.py --config configs/metr_la_graph_gaussian_cheb.yaml

# ============================================
# PEMS-BAY Dataset
# ============================================
echo ""
echo "============================================"
echo "PEMS-BAY Dataset (6 experiments)"
echo "============================================"

echo ""
echo ">>> [1/6] PEMS-BAY: Gaussian Prior + MLP (baseline)"
python train.py --config configs/pems_bay_gaussian_mlp.yaml

echo ""
echo ">>> [2/6] PEMS-BAY: Gaussian Prior + GNN"
python train.py --config configs/pems_bay_gaussian_gnn.yaml

echo ""
echo ">>> [3/6] PEMS-BAY: Gaussian Prior + Cheb"
python train.py --config configs/pems_bay_gaussian_cheb.yaml

echo ""
echo ">>> [4/6] PEMS-BAY: Graph Gaussian Prior + MLP"
python train.py --config configs/pems_bay_graph_gaussian_mlp.yaml

echo ""
echo ">>> [5/6] PEMS-BAY: Graph Gaussian Prior + GNN"
python train.py --config configs/pems_bay_graph_gaussian_gnn.yaml

echo ""
echo ">>> [6/6] PEMS-BAY: Graph Gaussian Prior + Cheb"
python train.py --config configs/pems_bay_graph_gaussian_cheb.yaml

echo ""
echo "=========================================="
echo "Ablation Study Complete! (12 experiments)"
echo "=========================================="
echo ""
echo "Results saved in ./checkpoints/"
echo ""
echo "To evaluate a specific checkpoint:"
echo "  python train.py --config <config> --eval_only --checkpoint <path>"
