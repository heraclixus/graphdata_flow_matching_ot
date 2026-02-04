#!/bin/bash
# Run full ablation study: (Prior, Velocity Field, OT Coupling) combinations
#
# ========== WITHOUT OT COUPLING ==========
# ┌─────────────────┬─────────────────┬─────────────────┬─────────────────┐
# │                 │   MLP Velocity  │   GNN Velocity  │  Cheb Velocity  │
# ├─────────────────┼─────────────────┼─────────────────┼─────────────────┤
# │ Gaussian Prior  │ gaussian_mlp    │ gaussian_gnn    │ gaussian_cheb   │
# │ Graph Prior     │ graph_gauss_mlp │ graph_gauss_gnn │ graph_gauss_cheb│
# └─────────────────┴─────────────────┴─────────────────┴─────────────────┘
#
# ========== WITH OT COUPLING ==========
# Key experiments to test if OT improves flow matching
#
# Velocity Field Types:
# - MLP: No graph structure (baseline)
# - GNN: Simple graph convolution (1-hop)
# - Cheb: Chebyshev spectral convolution (K-hop)
#
# OT Coupling Types:
# - independent: Standard CFM (no OT)
# - exact: Exact OT coupling (minibatch OT)

set -e

echo "=========================================="
echo "Full Ablation Study: Prior x Velocity x OT"
echo "=========================================="

# ============================================
# METR-LA Dataset - Without OT
# ============================================
echo ""
echo "============================================"
echo "METR-LA Dataset - Independent Coupling"
echo "============================================"

echo ""
echo ">>> [1/6] METR-LA: Gaussian Prior + MLP"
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
# METR-LA Dataset - With OT
# ============================================
echo ""
echo "============================================"
echo "METR-LA Dataset - OT Coupling"
echo "============================================"

echo ""
echo ">>> [1/4] METR-LA: Gaussian Prior + GNN + OT"
python train.py --config configs/metr_la_gaussian_gnn_ot.yaml

echo ""
echo ">>> [2/4] METR-LA: Gaussian Prior + Cheb + OT"
python train.py --config configs/metr_la_gaussian_cheb_ot.yaml

echo ""
echo ">>> [3/4] METR-LA: Graph Gaussian Prior + MLP + OT"
python train.py --config configs/metr_la_graph_gaussian_mlp_ot.yaml

echo ""
echo ">>> [4/4] METR-LA: Graph Gaussian Prior + GNN + OT"
python train.py --config configs/metr_la_graph_gaussian_gnn_ot.yaml

# ============================================
# PEMS-BAY Dataset - Without OT
# ============================================
echo ""
echo "============================================"
echo "PEMS-BAY Dataset - Independent Coupling"
echo "============================================"

echo ""
echo ">>> [1/6] PEMS-BAY: Gaussian Prior + MLP"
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

# ============================================
# PEMS-BAY Dataset - With OT
# ============================================
echo ""
echo "============================================"
echo "PEMS-BAY Dataset - OT Coupling"
echo "============================================"

echo ""
echo ">>> [1/2] PEMS-BAY: Gaussian Prior + GNN + OT"
python train.py --config configs/pems_bay_gaussian_gnn_ot.yaml

echo ""
echo ">>> [2/2] PEMS-BAY: Graph Gaussian Prior + GNN + OT"
python train.py --config configs/pems_bay_graph_gaussian_gnn_ot.yaml

# ============================================
# GASDE Baseline
# ============================================
echo ""
echo "============================================"
echo "GASDE Baseline (Graph-Aware SDE)"
echo "============================================"

echo ""
echo ">>> [1/2] METR-LA: GASDE Baseline"
python train.py --config configs/metr_la_gasde.yaml

echo ""
echo ">>> [2/2] PEMS-BAY: GASDE Baseline"
python train.py --config configs/pems_bay_gasde.yaml

# ============================================
# DiffSTG Baseline
# ============================================
echo ""
echo "============================================"
echo "DiffSTG Baseline (DDPM U-Net)"
echo "============================================"

echo ""
echo ">>> [1/2] METR-LA: DiffSTG Baseline"
python train.py --config configs/metr_la_diffstg.yaml

echo ""
echo ">>> [2/2] PEMS-BAY: DiffSTG Baseline"
python train.py --config configs/pems_bay_diffstg.yaml

echo ""
echo "=========================================="
echo "Ablation Study Complete!"
echo "=========================================="
echo ""
echo "Total experiments: 22"
echo "  - METR-LA CFM (no OT): 6"
echo "  - METR-LA CFM (with OT): 4"
echo "  - PEMS-BAY CFM (no OT): 6"
echo "  - PEMS-BAY CFM (with OT): 2"
echo "  - GASDE Baseline: 2"
echo "  - DiffSTG Baseline: 2"
echo ""
echo "Results saved in ./checkpoints/"
