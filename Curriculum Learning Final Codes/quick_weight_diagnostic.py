"""
Quick diagnostic: Test 9 weight combinations (normalized to sum to 1.0) to find best weighting.
Tests on PROTEINS dataset with curriculum learning, 20 epochs for speed.
Generates comprehensive accuracy plots comparing different weight combinations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from topological_curriculum_only_topo_features import (
    run_experiment, load_custom_graph_dataset
)
from torch_geometric.datasets import TUDataset

def quick_weight_diagnostic(dataset_name='PROTEINS', gnn_type='GIN', epochs=20, hidden_dim=64, device=None, start_config=1):
    """Test 18 weight combinations where all weights sum to exactly 1.0."""
    
    # Define 18 weight combinations (all sum to exactly 1.0)
    # Format: (h1_weight, h0_weight, entropy_weight)
    # Verified: each tuple sums to 1.0
    weight_combinations = [
        # Group 1: Equal emphasis variants (1/3 each)
        (0.333, 0.333, 0.334),
        (0.34, 0.33, 0.33),
        
        # Group 2: H1 emphasis (40-60%)
        (0.4, 0.3, 0.3),
        (0.5, 0.25, 0.25),
        (0.6, 0.2, 0.2),
        
        # Group 3: H0 emphasis (40-60%)
        (0.3, 0.4, 0.3),
        (0.25, 0.5, 0.25),
        (0.2, 0.6, 0.2),
        
        # Group 4: Entropy emphasis (40-60%)
        (0.3, 0.3, 0.4),
        (0.25, 0.25, 0.5),
        (0.2, 0.2, 0.6),
        
        # Group 5: Mixed combinations
        (0.35, 0.35, 0.3),
        (0.35, 0.3, 0.35),
        (0.3, 0.35, 0.35),
        
        # Group 6: Asymmetric combinations
        (0.45, 0.35, 0.2),
        (0.35, 0.45, 0.2),
        (0.2, 0.45, 0.35),
        (0.4, 0.2, 0.4),
    ]
    
    # Verify all weights sum to 1.0
    print("\nVerifying 18 weight combinations sum to 1.0:")
    for idx, (h1, h0, ent) in enumerate(weight_combinations, 1):
        weight_sum = h1 + h0 + ent
        print(f"  Config {idx:2d}: H1={h1:.2f} + H0={h0:.2f} + Ent={ent:.2f} = {weight_sum:.3f}", end="")
        if abs(weight_sum - 1.0) < 0.001:
            print(" ✓")
        else:
            print(f" WARNING: Sum is {weight_sum:.3f}")
    print()
    
    # Create new output directory for all results
    output_base_dir = 'weight_accuracy_comparison_outputs'
    os.makedirs(output_base_dir, exist_ok=True)
    
    # Subdirectories within the new output directory
    vis_base_dir = f'{output_base_dir}/config_visualizations'
    results_dir = f'{output_base_dir}/results'
    os.makedirs(vis_base_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    normalization = 'minmax'
    results = []
    
    print("\n" + "="*80)
    print(f"QUICK WEIGHT DIAGNOSTIC: {dataset_name} ({gnn_type})")
    print(f"Testing {len(weight_combinations)} weight combinations")
    print(f"Normalization: {normalization} | Epochs: {epochs}")
    print("="*80 + "\n")
    
    for idx, (h1_w, h0_w, entropy_w) in enumerate(weight_combinations[start_config-1:], start_config):
        config_str = f"[{idx}/{len(weight_combinations)}] H1={h1_w:.1f} H0={h0_w:.1f} Ent={entropy_w:.1f}"
        print(config_str, end=' ... ', flush=True)
        
        try:
            vis_dir = f"{vis_base_dir}/config_{idx}"
            os.makedirs(vis_dir, exist_ok=True)
            
            best_acc, results_dict = run_experiment(
                dataset_name=dataset_name,
                gnn_type=gnn_type,
                epochs=epochs,
                hidden_dim=hidden_dim,
                device=device,
                visualization_dir=vis_dir,
                ripser_thresh=None,
                normalization=normalization,
                h1_weight=h1_w,
                h0_weight=h0_w,
                entropy_weight=entropy_w
            )
            
            results.append({
                'h1_weight': h1_w,
                'h0_weight': h0_w,
                'entropy_weight': entropy_w,
                'weight_sum': round(h1_w + h0_w + entropy_w, 10),
                'test_accuracy': best_acc
            })
            print(f"Acc: {best_acc:.4f}")
        except Exception as e:
            print(f"ERROR: {str(e)[:50]}")
            results.append({
                'h1_weight': h1_w,
                'h0_weight': h0_w,
                'entropy_weight': entropy_w,
                'weight_sum': round(h1_w + h0_w + entropy_w, 10),
                'test_accuracy': None
            })
    
    # Save results
    df_results = pd.DataFrame(results)
    csv_path = f'{results_dir}/weight_diagnostic_results.csv'
    df_results.to_csv(csv_path, index=False)
    
    # Find best
    valid_results = df_results[df_results['test_accuracy'].notna()]
    if len(valid_results) > 0:
        best_idx = valid_results['test_accuracy'].idxmax()
        best_row = valid_results.loc[best_idx]
        
        print("\n" + "="*80)
        print("BEST CONFIGURATION FOUND:")
        print(f"  H1 Weight:      {best_row['h1_weight']:.1f}")
        print(f"  H0 Weight:      {best_row['h0_weight']:.1f}")
        print(f"  Entropy Weight: {best_row['entropy_weight']:.1f}")
        print(f"  Weight Sum:     {best_row['weight_sum']:.10f}")
        print(f"  Test Accuracy:  {best_row['test_accuracy']:.4f}")
        print("="*80 + "\n")
    
    # Plot results - Comprehensive accuracy visualizations
    try:
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)
        
        # Plot 1: Bar chart of accuracies by configuration (with sum verification)
        ax1 = fig.add_subplot(gs[0, :])
        valid = df_results[df_results['test_accuracy'].notna()].copy()
        valid['config'] = (
            'H1=' + valid['h1_weight'].round(2).astype(str) + 
            ' H0=' + valid['h0_weight'].round(2).astype(str) + 
            ' E=' + valid['entropy_weight'].round(2).astype(str)
        )
        colors = ['red' if acc == valid['test_accuracy'].max() else 'steelblue' 
                  for acc in valid['test_accuracy']]
        bars = ax1.bar(range(len(valid)), valid['test_accuracy'], color=colors, edgecolor='black', linewidth=1.5)
        ax1.set_xticks(range(len(valid)))
        ax1.set_xticklabels(valid['config'], rotation=45, ha='right', fontsize=9)
        ax1.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
        ax1.set_title(f'Test Accuracy by Weight Combination\n{dataset_name} ({gnn_type}) | 20 Epochs | {len(valid)} Configs', 
                     fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.axhline(y=valid['test_accuracy'].mean(), color='green', linestyle='--', 
                   label=f'Mean Acc: {valid["test_accuracy"].mean():.4f}', linewidth=2)
        ax1.axhline(y=valid['test_accuracy'].max(), color='red', linestyle='--', 
                   label=f'Best Acc: {valid["test_accuracy"].max():.4f}', linewidth=2)
        
        # Add value labels on bars
        for bar, acc in zip(bars, valid['test_accuracy']):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{acc:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=10)
        
        # Plot 2: Accuracy vs H1 Weight
        ax2 = fig.add_subplot(gs[1, 0])
        h1_grouped = valid.groupby('h1_weight')['test_accuracy'].agg(['mean', 'std', 'count'])
        ax2.errorbar(h1_grouped.index, h1_grouped['mean'], yerr=h1_grouped['std'], 
                    fmt='o-', markersize=10, linewidth=2.5, capsize=5, capthick=2, color='steelblue')
        ax2.set_xlabel('H1 Weight', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Test Accuracy', fontsize=11, fontweight='bold')
        ax2.set_title('Accuracy vs H1 Weight\n(error bars = ±std)', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([valid['test_accuracy'].min() - 0.01, valid['test_accuracy'].max() + 0.01])
        
        # Plot 3: Accuracy vs H0 Weight
        ax3 = fig.add_subplot(gs[1, 1])
        h0_grouped = valid.groupby('h0_weight')['test_accuracy'].agg(['mean', 'std', 'count'])
        ax3.errorbar(h0_grouped.index, h0_grouped['mean'], yerr=h0_grouped['std'], 
                    fmt='s-', markersize=10, linewidth=2.5, capsize=5, capthick=2, color='darkgreen')
        ax3.set_xlabel('H0 Weight', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Test Accuracy', fontsize=11, fontweight='bold')
        ax3.set_title('Accuracy vs H0 Weight\n(error bars = ±std)', fontsize=11, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([valid['test_accuracy'].min() - 0.01, valid['test_accuracy'].max() + 0.01])
        
        # Plot 4: Accuracy vs Entropy Weight
        ax4 = fig.add_subplot(gs[2, 0])
        ent_grouped = valid.groupby('entropy_weight')['test_accuracy'].agg(['mean', 'std', 'count'])
        ax4.errorbar(ent_grouped.index, ent_grouped['mean'], yerr=ent_grouped['std'], 
                    fmt='^-', markersize=10, linewidth=2.5, capsize=5, capthick=2, color='darkred')
        ax4.set_xlabel('Entropy Weight', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Test Accuracy', fontsize=11, fontweight='bold')
        ax4.set_title('Accuracy vs Entropy Weight\n(error bars = ±std)', fontsize=11, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim([valid['test_accuracy'].min() - 0.01, valid['test_accuracy'].max() + 0.01])
        
        # Plot 5: 3D scatter (H1 vs H0 vs Accuracy, sized by Entropy)
        ax5 = fig.add_subplot(gs[2, 1])
        scatter = ax5.scatter(
            valid['h1_weight'], 
            valid['h0_weight'], 
            s=valid['entropy_weight']*800,
            c=valid['test_accuracy'],
            cmap='RdYlGn',
            alpha=0.7,
            edgecolors='black',
            linewidth=1.5,
            vmin=valid['test_accuracy'].min(),
            vmax=valid['test_accuracy'].max()
        )
        ax5.set_xlabel('H1 Weight', fontsize=11, fontweight='bold')
        ax5.set_ylabel('H0 Weight', fontsize=11, fontweight='bold')
        ax5.set_title('Weight Space Visualization\n(size=entropy, color=accuracy)', fontsize=11, fontweight='bold')
        cbar = plt.colorbar(scatter, ax=ax5)
        cbar.set_label('Test Accuracy', fontsize=10, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = f'{results_dir}/weight_diagnostic_comprehensive_{len(valid)}_configs.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved comprehensive plot: {plot_path}")
    except Exception as e:
        print(f"Warning: Could not create comprehensive plots: {str(e)[:80]}")
    
    # Create focused weight vs accuracy comparison plot
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        valid = df_results[df_results['test_accuracy'].notna()].copy()
        
        # H1 weight analysis
        h1_data = valid.groupby('h1_weight')['test_accuracy'].apply(list)
        h1_means = valid.groupby('h1_weight')['test_accuracy'].mean()
        h1_stds = valid.groupby('h1_weight')['test_accuracy'].std()
        axes[0].bar(range(len(h1_means)), h1_means.values, yerr=h1_stds.values, 
                   capsize=5, color='steelblue', edgecolor='black', linewidth=1.5, alpha=0.8)
        axes[0].set_xticks(range(len(h1_means)))
        axes[0].set_xticklabels([f'{x:.2f}' for x in h1_means.index], fontsize=10)
        axes[0].set_xlabel('H1 Weight', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Mean Test Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_title('Impact of H1 Weight on Accuracy\n(error bars = ±std)', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y')
        
        # H0 weight analysis
        h0_data = valid.groupby('h0_weight')['test_accuracy'].apply(list)
        h0_means = valid.groupby('h0_weight')['test_accuracy'].mean()
        h0_stds = valid.groupby('h0_weight')['test_accuracy'].std()
        axes[1].bar(range(len(h0_means)), h0_means.values, yerr=h0_stds.values, 
                   capsize=5, color='darkgreen', edgecolor='black', linewidth=1.5, alpha=0.8)
        axes[1].set_xticks(range(len(h0_means)))
        axes[1].set_xticklabels([f'{x:.2f}' for x in h0_means.index], fontsize=10)
        axes[1].set_xlabel('H0 Weight', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Mean Test Accuracy', fontsize=12, fontweight='bold')
        axes[1].set_title('Impact of H0 Weight on Accuracy\n(error bars = ±std)', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Entropy weight analysis
        ent_data = valid.groupby('entropy_weight')['test_accuracy'].apply(list)
        ent_means = valid.groupby('entropy_weight')['test_accuracy'].mean()
        ent_stds = valid.groupby('entropy_weight')['test_accuracy'].std()
        axes[2].bar(range(len(ent_means)), ent_means.values, yerr=ent_stds.values, 
                   capsize=5, color='darkred', edgecolor='black', linewidth=1.5, alpha=0.8)
        axes[2].set_xticks(range(len(ent_means)))
        axes[2].set_xticklabels([f'{x:.2f}' for x in ent_means.index], fontsize=10)
        axes[2].set_xlabel('Entropy Weight', fontsize=12, fontweight='bold')
        axes[2].set_ylabel('Mean Test Accuracy', fontsize=12, fontweight='bold')
        axes[2].set_title('Impact of Entropy Weight on Accuracy\n(error bars = ±std)', fontsize=12, fontweight='bold')
        axes[2].grid(True, alpha=0.3, axis='y')
        
        # Add overall statistics
        fig.suptitle(f'Weight vs Accuracy Comparison | {dataset_name} {gnn_type} | {len(valid)} Configs\n' +
                    f'Best: {valid["test_accuracy"].max():.4f} | Mean: {valid["test_accuracy"].mean():.4f} | Std: {valid["test_accuracy"].std():.4f}',
                    fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        comp_plot_path = f'{results_dir}/weight_vs_accuracy_comparison.png'
        plt.savefig(comp_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved weight comparison plot: {comp_plot_path}")
    except Exception as e:
        print(f"Warning: Could not create weight comparison plot: {str(e)[:80]}")
    
    # Save CSV to results directory
    csv_path = f'{results_dir}/weight_diagnostic_results.csv'
    df_results.to_csv(csv_path, index=False)
    print(f"✓ Saved CSV results: {csv_path}\n")
    
    return df_results


if __name__ == '__main__':
    device = torch.device('cpu')
    print(f"Using device: {device}")
    
    # Run quick diagnostic
    results_df = quick_weight_diagnostic(
        dataset_name='PROTEINS',
        gnn_type='GIN',
        epochs=20,
        hidden_dim=64,
        device=device,
        start_config=5
    )
    
    # Display summary table
    print("="*80)
    print("SUMMARY TABLE")
    print("="*80)
    valid = results_df[results_df['test_accuracy'].notna()]
    print(valid.to_string(index=False))
    print("="*80)
