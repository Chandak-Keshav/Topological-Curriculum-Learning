#!/usr/bin/env python
"""
Quick weight and normalization sweep on topological_curriculum_only_topo_features.py
Tests configurations on a small dataset for fast feedback.
"""

import os
import torch
import pandas as pd
import numpy as np

def main():
    """Run a quick weight and normalization sweep."""
    
    device = torch.device('cpu')
    print(f"Device: {device}\n")
    
    # Create output dir
    os.makedirs('results_topo_only/weight_norm_sweep_quick', exist_ok=True)
    
    # Test different normalization methods and weight combos on PROTEINS with short epoch
    from topological_curriculum_only_topo_features import run_experiment
    
    # Quick test: 3 normalization methods, 3 weight combos, 15 epochs
    normalizations = ['minmax', 'robust', 'quantile']
    weight_combos = [
        (1.0, 1.0, 1.0),  # Equal weights
        (1.0, 1.0, 2.0),  # Entropy boosted
        (0.5, 0.5, 3.0),  # Entropy heavily boosted
    ]
    
    results = []
    total = len(normalizations) * len(weight_combos)
    current = 0
    
    print("="*80)
    print("QUICK WEIGHT & NORMALIZATION SWEEP: PROTEINS Dataset")
    print(f"Testing {total} configurations with 15 epochs each")
    print("="*80 + "\n")
    
    for norm in normalizations:
        for h1_w, h0_w, ent_w in weight_combos:
            current += 1
            config_str = f"[{current}/{total}] norm={norm:<8} H1={h1_w:.1f} H0={h0_w:.1f} Ent={ent_w:.1f}"
            print(config_str, end=' ... ', flush=True)
            
            try:
                vis_dir = f'results_topo_only/weight_norm_sweep_quick/{norm}_{h1_w}_{h0_w}_{ent_w}'
                best_acc, _ = run_experiment(
                    dataset_name='PROTEINS',
                    gnn_type='GIN',
                    epochs=15,
                    hidden_dim=64,
                    device=device,
                    visualization_dir=vis_dir,
                    normalization=norm,
                    h1_weight=h1_w,
                    h0_weight=h0_w,
                    entropy_weight=ent_w
                )
                results.append({
                    'normalization': norm,
                    'h1_weight': h1_w,
                    'h0_weight': h0_w,
                    'entropy_weight': ent_w,
                    'test_accuracy': best_acc
                })
                print(f"✓ Acc: {best_acc:.4f}")
            except Exception as e:
                results.append({
                    'normalization': norm,
                    'h1_weight': h1_w,
                    'h0_weight': h0_w,
                    'entropy_weight': ent_w,
                    'test_accuracy': None,
                    'error': str(e)[:50]
                })
                print(f"✗ ERROR")
    
    # Save and analyze
    df = pd.DataFrame(results)
    csv_path = 'results_topo_only/weight_norm_sweep_quick/results.csv'
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to: {csv_path}\n")
    
    # Find best
    valid = df[df['test_accuracy'].notna()].copy()
    if len(valid) > 0:
        print("="*80)
        print("RESULTS SUMMARY")
        print("="*80)
        print("\nAll Results:")
        for _, row in valid.iterrows():
            print(f"  {row['normalization']:<8} | H1={row['h1_weight']:.1f} H0={row['h0_weight']:.1f} Ent={row['entropy_weight']:.1f} => Acc={row['test_accuracy']:.4f}")
        
        best = valid.loc[valid['test_accuracy'].idxmax()]
        print("\n" + "="*80)
        print("BEST CONFIGURATION")
        print("="*80)
        print(f"Normalization: {best['normalization']}")
        print(f"H1 Weight:     {best['h1_weight']}")
        print(f"H0 Weight:     {best['h0_weight']}")
        print(f"Entropy Weight: {best['entropy_weight']}")
        print(f"Test Accuracy: {best['test_accuracy']:.4f}")
        print("="*80)

if __name__ == '__main__':
    main()
