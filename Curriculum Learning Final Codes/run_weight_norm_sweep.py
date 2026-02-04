#!/usr/bin/env python
"""
Quick sweep of weight combinations and normalization methods on a chosen dataset.
This identifies the best configuration for topological curriculum learning.
"""

import sys
import os
import torch
import numpy as np
import pandas as pd

# Import the topological curriculum module
from topological_curriculum_only_topo_features import sweep_weight_and_normalization

def main():
    """Run weight and normalization sweep for quick parameter exploration."""
    
    # Set device
    device = torch.device('cpu')
    print(f"Using device: {device}\n")
    
    # Discover available datasets
    base = os.path.join(os.getcwd(), 'dataset')
    candidates = []
    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if os.path.isdir(path):
                candidates.append(name)
    
    if len(candidates) == 0:
        candidates = ['PROTEINS']
    
    print(f"Available datasets: {candidates}\n")
    
    # Choose dataset
    if len(candidates) > 0:
        chosen_dataset = candidates[0]  # Default to first dataset
        print(f"Running sweep on: {chosen_dataset}")
    else:
        print("ERROR: No datasets found!")
        return
    
    # ========================================================================
    # PHASE 1: WEIGHT & NORMALIZATION SWEEP
    # ========================================================================
    print("\n" + "="*80)
    print("PHASE 1: WEIGHT & NORMALIZATION SWEEP")
    print("="*80)
    print("\nThis phase tests various combinations of:")
    print("  - Normalization methods: minmax, zscore, robust, quantile")
    print("  - H1 weight: 0.5, 1.0, 1.5, 2.0")
    print("  - H0 weight: 0.5, 1.0, 1.5, 2.0")
    print("  - Entropy weight: 0.5, 1.0, 1.5, 2.0, 3.0")
    print(f"\nTotal configurations: 4 * 4 * 4 * 5 = 320")
    print(f"Using quick sweep with 20 epochs per configuration.")
    print("="*80 + "\n")
    
    try:
        df_results, best_config = sweep_weight_and_normalization(
            dataset_name=chosen_dataset,
            gnn_type='GIN',
            epochs=20,  # Quick sweep
            hidden_dim=64,
            device=device,
            visualization_dir='results_topo_only/weight_norm_sweep'
        )
        
        if best_config:
            print("\n" + "="*80)
            print("SUMMARY OF BEST CONFIGURATION")
            print("="*80)
            print(f"Normalization Method:  {best_config['normalization']}")
            print(f"H1 Weight:             {best_config['h1_weight']}")
            print(f"H0 Weight:             {best_config['h0_weight']}")
            print(f"Entropy Weight:        {best_config['entropy_weight']}")
            print(f"Test Accuracy:         {best_config['test_accuracy']:.4f}")
            print("="*80 + "\n")
            
            # Top 5 configurations
            valid_results = df_results[df_results['test_accuracy'].notna()].copy()
            if len(valid_results) > 0:
                print("\nTOP 5 CONFIGURATIONS BY ACCURACY:\n")
                top5 = valid_results.nlargest(5, 'test_accuracy')
                for idx, (_, row) in enumerate(top5.iterrows(), 1):
                    print(f"{idx}. Acc={row['test_accuracy']:.4f} | {row['normalization']:<8} | "
                          f"H1={row['h1_weight']:.1f} H0={row['h0_weight']:.1f} Ent={row['entropy_weight']:.1f}")
        else:
            print("ERROR: No valid configurations found!")
            
    except Exception as e:
        print(f"\nERROR during sweep: {str(e)}\n")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
