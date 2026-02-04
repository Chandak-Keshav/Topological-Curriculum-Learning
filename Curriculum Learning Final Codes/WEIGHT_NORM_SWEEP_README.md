# Weight & Normalization Sweep Implementation Summary

## Overview
Implemented a comprehensive weight and normalization parameter sweep system for topological curriculum learning on graph neural networks.

## Changes Made

### 1. **Feature Group Weighting (3-Subtype System)**
Split the 11 topological features into 3 groups with independent weights:

- **H1 Features (5 features)**: `[total_pers_H1, mean_pers_H1, std_pers_H1, max_pers_H1, n_holes]`
  - Weight parameter: `h1_weight`
  
- **H0 Features (3 features)**: `[total_pers_H0, mean_pers_H0, max_pers_H0]`
  - Weight parameter: `h0_weight`
  
- **Entropy Features (3 features)**: `[norm_entropy_H0, norm_entropy_H1, norm_entropy_combined]`
  - Weight parameter: `entropy_weight`

**Implementation**: Each group is independently normalized, then difficulty is computed as a weighted average:
```python
difficulty = (h1_difficulty * h1_weight + h0_difficulty * h0_weight + entropy_difficulty * entropy_weight) / weights_sum
```

### 2. **Multiple Normalization Methods**
Added `normalize_features()` function supporting 4 normalization methods:

- **`minmax`**: Min-Max scaling to [0, 1]
- **`zscore`**: StandardScaler (zero mean, unit variance)
- **`robust`**: RobustScaler (robust to outliers)
- **`quantile`**: QuantileTransformer (uniform distribution)

All methods handle NaN/Inf values by replacing with median or 0.

### 3. **Parameter Sweep Function**
Implemented `sweep_weight_and_normalization()` in `topological_curriculum_only_topo_features.py`:

- Tests combinations of:
  - Normalization methods: 4 choices
  - H1 weight: [0.5, 1.0, 1.5, 2.0]
  - H0 weight: [0.5, 1.0, 1.5, 2.0]
  - Entropy weight: [0.5, 1.0, 1.5, 2.0, 3.0]
  - **Total: 4 × 4 × 4 × 5 = 320 configurations**

- Outputs:
  - CSV with all configuration results: `weight_norm_sweep_results.csv`
  - Best configuration: `best_configuration.csv`
  - Comparison plots: `weight_norm_comparison.png` (4-subplot analysis)

### 4. **Updated Function Signatures**
- `compute_difficulty()`: Now accepts `normalization`, `h1_weight`, `h0_weight`, `entropy_weight` parameters
- `run_experiment()`: Propagates weight and normalization parameters throughout the pipeline

### 5. **Quick Sweep Script**
Created `quick_weight_norm_sweep.py` for rapid parameter exploration:
- Tests 9 configurations (3 normalizations × 3 weight combos)
- Uses 15 epochs for quick feedback
- Saves results to `results_topo_only/weight_norm_sweep_quick/`

## Files Modified

1. **`topological_curriculum_only_topo_features.py`**
   - Added `normalize_features()` function
   - Updated `compute_difficulty()` with weight and normalization parameters
   - Added `sweep_weight_and_normalization()` function
   - Updated `run_experiment()` signature

2. **`run_weight_norm_sweep.py`** (New)
   - Full sweep with comprehensive results and plots

3. **`quick_weight_norm_sweep.py`** (New)
   - Quick sweep for rapid parameter exploration

## Expected Outputs

### From `quick_weight_norm_sweep.py`:
```
results_topo_only/weight_norm_sweep_quick/
├── results.csv                    # All 9 configuration results
└── Printed summary with best config
```

### From `sweep_weight_and_normalization()`:
```
results_topo_only/weight_norm_sweep/
├── weight_norm_sweep_results.csv  # All 320 configuration results
├── best_configuration.csv         # Best single config
└── weight_norm_comparison.png     # 4-panel analysis plot
```

## Next Steps

1. **Run Quick Sweep**: `python quick_weight_norm_sweep.py` (5-10 minutes)
   - Identify which normalization method works best
   - Identify best weight combination
   
2. **Use Best Config**: Integrate best configuration into main training pipeline
   
3. **Validate on Multiple Datasets**: Test best config on NCI1, NCI109, IMDB-MULTI
   
4. **Publication**: Document results showing:
   - Accuracy vs. normalization method
   - Sensitivity to weight parameters
   - Best performing configuration

## Key Features

✓ Robust NaN/Inf handling (replace → median → fallback 0)
✓ Multiple normalization methods for algorithm flexibility
✓ Per-group feature weighting (H1, H0, entropy independent)
✓ CSV export of all results for further analysis
✓ Matplotlib visualizations comparing configurations
✓ Both quick diagnostic and full comprehensive sweeps

---

**Status**: Ready for experimentation. Run `quick_weight_norm_sweep.py` to identify best configuration quickly.
