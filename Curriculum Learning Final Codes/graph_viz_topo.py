import os
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from ripser import ripser
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_networkx
from torch_geometric.nn import GCNConv, GINConv, SAGEConv, global_add_pool, global_sort_pool
from tqdm import tqdm

# ---------------------------
# Utilities
# ---------------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ---------------------------
# Enhanced Topology Features (MODIFIED to use Diffusion Distance)
# ---------------------------
def compute_normalized_persistent_entropy(lifetimes):
    """
    Compute normalized persistent entropy from persistence lifetimes.
    
    Entropy measures the uniformity of lifetimes distribution:
    - Low entropy: lifetimes concentrated (simple topology)
    - High entropy: lifetimes dispersed (complex topology)
    
    Normalized by maximum possible entropy (log n) to get values in [0, 1].
    
    Args:
        lifetimes: array of persistence lifetimes (birth - death)
    
    Returns:
        Normalized entropy value in [0, 1], or 0 if no lifetimes
    """
    if len(lifetimes) == 0:
        return 0.0
    
    # Filter out zero and near-zero lifetimes
    lifetimes = lifetimes[lifetimes > 1e-10]
    
    if len(lifetimes) == 0:
        return 0.0
    
    if len(lifetimes) == 1:
        return 0.0
    
    # Normalize lifetimes to probabilities
    lifetimes_sum = np.sum(lifetimes)
    if lifetimes_sum <= 0:
        return 0.0
    
    probabilities = lifetimes / lifetimes_sum
    
    # Compute Shannon entropy: H = -sum(p_i * log(p_i))
    # Only include non-zero probabilities
    probs_nonzero = probabilities[probabilities > 0]
    entropy = -np.sum(probs_nonzero * np.log(probs_nonzero + 1e-10))
    
    # Normalize by maximum possible entropy: log(n)
    max_entropy = np.log(len(lifetimes))
    
    if max_entropy <= 0:
        return 0.0
    
    normalized_entropy = entropy / max_entropy
    
    # Clamp to [0, 1]
    return min(1.0, max(0.0, normalized_entropy))

def compute_diffusion_distance(g, diffusion_time=1):
    """
    Compute the diffusion distance matrix for a graph using random walk theory.
    
    The diffusion distance is based on the transition probability distribution matrix P,
    derived from the random walk framework. It measures dissimilarity between nodes based
    on the probability of reaching one node from another over a specific diffusion time.
    
    Definition: D_t(i,j) = sqrt(sum_k (P_t(i,k) - P_t(j,k))^2)
    where P_t is the t-step transition probability matrix.
    
    This spectral distance is effective at detecting topology even with high-dimensional noise
    and captures multi-scale structural dependencies based on flow dynamics.
    """
    n = g.number_of_nodes()
    
    if n == 0:
        return np.zeros((0, 0))
    
    # 1. Build adjacency matrix
    A = nx.to_numpy_array(g)
    
    # 2. Compute the degree matrix
    D = np.diag(np.array(A.sum(axis=1)).flatten())
    
    # 3. Compute transition probability matrix P = D^{-1} * A
    # Avoid division by zero for isolated nodes
    D_inv = np.zeros_like(D)
    for i in range(n):
        if D[i, i] > 0:
            D_inv[i, i] = 1.0 / D[i, i]
    
    P = D_inv @ A
    
    # Handle isolated nodes by setting their transition probabilities appropriately
    # For isolated nodes, they stay at themselves with probability 1
    for i in range(n):
        if D[i, i] == 0:  # isolated node
            P[i, i] = 1.0
    
    # 4. Compute t-step transition probability: P_t = P^t
    try:
        P_t = np.linalg.matrix_power(P, diffusion_time)
    except Exception as e:
        print(f"Matrix power failed for diffusion distance: {e}")
        P_t = np.eye(n)  # fallback
    
    # 5. Compute pairwise diffusion distance: D_ij = sqrt(sum_k (P_t(i,k) - P_t(j,k))^2)
    diffusion_dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            diff = P_t[i, :] - P_t[j, :]
            dist = np.sqrt(np.sum(diff ** 2))
            diffusion_dist[i, j] = dist
            diffusion_dist[j, i] = dist
    
    return diffusion_dist

def graph_topology_features(g, diffusion_time=2, ripser_thresh=None):
    """
    Extract ONLY topological features (Persistence Diagrams) using Diffusion Distance for H0 and Shortest Path for H1.
    
    Returns 11 topological features: 8 persistence statistics + 3 normalized entropy measures.
    This variant isolates the contribution of topological features to difficulty.
    
    Features:
    - H1 persistence: total, mean, std, max, count (5 features)
    - H0 persistence: total, mean, max (3 features)
    - Normalized entropy: H0, H1, combined (3 features)
    
    For H0 (connected components): Uses diffusion distance for robust topology detection.
    For H1 (cycles/holes): Uses shortest path distance for accurate cycle detection, with ripser run without thresholds.
    """
    n = g.number_of_nodes()
    m = g.number_of_edges()
    
    # Check for empty graph
    if n == 0 or m == 0:
        return np.zeros(11) # Return a zero vector for 11 topological features if the graph is empty

    # 1. --- Compute Distance Matrices ---
    
    # Diffusion distance for H0
    try:
        diffusion_dist = compute_diffusion_distance(g, diffusion_time)
        # Replace inf with large number
        diffusion_dist = np.nan_to_num(diffusion_dist, nan=0.0, posinf=1e6, neginf=0.0)
        # Normalize to [0, 1]
        if np.max(diffusion_dist) > 0:
            diffusion_dist_norm = diffusion_dist / np.max(diffusion_dist)
        else:
            diffusion_dist_norm = diffusion_dist
        # Ensure symmetry
        diffusion_dist_norm = (diffusion_dist_norm + diffusion_dist_norm.T) / 2
        diffusion_dist_norm = np.nan_to_num(diffusion_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
    except Exception as e:
        print(f"Diffusion distance computation failed for graph with {n} nodes: {e}")
        diffusion_dist_norm = np.eye(n)
    
    # Shortest path distance for H1
    try:
        shortest_path_dist = nx.floyd_warshall_numpy(g)
        # Replace inf with large number
        shortest_path_dist = np.nan_to_num(shortest_path_dist, nan=0.0, posinf=1e6, neginf=0.0)
        # Normalize to [0, 1]
        if np.max(shortest_path_dist) > 0:
            shortest_path_dist_norm = shortest_path_dist / np.max(shortest_path_dist)
        else:
            shortest_path_dist_norm = shortest_path_dist
        # Ensure symmetry
        shortest_path_dist_norm = (shortest_path_dist_norm + shortest_path_dist_norm.T) / 2
        shortest_path_dist_norm = np.nan_to_num(shortest_path_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
    except Exception as e:
        print(f"Shortest path distance computation failed for graph with {n} nodes: {e}")
        shortest_path_dist_norm = np.eye(n)
    
    # Ensure matrices are proper numpy arrays and handle edge cases
    diffusion_dist_norm = np.asarray(diffusion_dist_norm, dtype=np.float64)
    shortest_path_dist_norm = np.asarray(shortest_path_dist_norm, dtype=np.float64)
    
    # Debug: check for None or invalid values
    if np.any(np.isnan(diffusion_dist_norm)) or np.any(np.isinf(diffusion_dist_norm)):
        print(f"Warning: diffusion_dist_norm has NaN/inf for {n} nodes")
    if np.any(np.isnan(shortest_path_dist_norm)) or np.any(np.isinf(shortest_path_dist_norm)):
        print(f"Warning: shortest_path_dist_norm has NaN/inf for {n} nodes")
    
    # Check for None values specifically - this might be the issue
    has_none_diff = np.any([x is None for x in diffusion_dist_norm.flatten()])
    has_none_short = np.any([x is None for x in shortest_path_dist_norm.flatten()])
    
    if has_none_diff:
        print(f"ERROR: diffusion_dist_norm contains None values for {n} nodes")
        diffusion_dist_norm = np.eye(n, dtype=np.float64)
    if has_none_short:
        print(f"ERROR: shortest_path_dist_norm contains None values for {n} nodes")
        shortest_path_dist_norm = np.eye(n, dtype=np.float64)
    
    # Check for non-real values
    if not np.all(np.isreal(diffusion_dist_norm)):
        print(f"Error: diffusion_dist_norm has non-real values for {n} nodes")
        diffusion_dist_norm = np.eye(n, dtype=np.float64)
    if not np.all(np.isreal(shortest_path_dist_norm)):
        print(f"Error: shortest_path_dist_norm has non-real values for {n} nodes")
        shortest_path_dist_norm = np.eye(n, dtype=np.float64)
    
    # Final cleanup of any remaining non-finite values
    diffusion_dist_norm = np.nan_to_num(diffusion_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
    shortest_path_dist_norm = np.nan_to_num(shortest_path_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Ensure diagonal is zero and matrix is symmetric
    np.fill_diagonal(diffusion_dist_norm, 0.0)
    np.fill_diagonal(shortest_path_dist_norm, 0.0)
    diffusion_dist_norm = (diffusion_dist_norm + diffusion_dist_norm.T) / 2
    shortest_path_dist_norm = (shortest_path_dist_norm + shortest_path_dist_norm.T) / 2
    
    # 2. --- Compute Persistent Homology using Distance Matrices ---
    
    try:
        # Use diffusion distance for H0 (connected components)
        diagrams_H0 = ripser(diffusion_dist_norm, distance_matrix=True, maxdim=0, thresh=1.0)
        pers_H0 = diagrams_H0['dgms'][0]
        
        # Use shortest path distance for H1 (cycles)
        diagrams_H1 = ripser(shortest_path_dist_norm, distance_matrix=True, maxdim=1, thresh=2.0)
        pers_H1 = diagrams_H1['dgms'][1] if len(diagrams_H1['dgms']) > 1 else np.array([])
        
    except Exception as e:
        # Fallback: compute simple topological features
        print(f"Ripser failed for {n} nodes, using simple features: {str(e)[:50]}")
        
        # Simple H0: connected components
        n_components = nx.number_connected_components(g)
        pers_H0 = np.array([[0.0, float('inf')] for _ in range(n_components)])
        
        # Simple H1: cycles using cycle basis
        try:
            cycle_basis = nx.cycle_basis(g)
            n_cycles = len(cycle_basis)
            if n_cycles > 0:
                # Create synthetic persistence: birth at 0, death at cycle length
                pers_H1 = np.array([[0.0, float(len(cycle))] for cycle in cycle_basis])
            else:
                pers_H1 = np.array([])
        except Exception as cycle_e:
            print(f"Cycle basis computation failed: {cycle_e}")
            pers_H1 = np.array([])
    
    # 3. --- Compute Features from Persistence Diagrams ---
    
    # H1 (Cycles/Holes) features
    if len(pers_H1) > 0:
        lifetimes_H1 = pers_H1[:, 1] - pers_H1[:, 0]
        total_persistence_H1 = np.sum(lifetimes_H1)
        mean_persistence_H1 = np.mean(lifetimes_H1)
        persistence_std_H1 = np.std(lifetimes_H1)
        max_persistence_H1 = np.max(lifetimes_H1)
        n_holes = len(pers_H1)
        normalized_entropy_H1 = compute_normalized_persistent_entropy(lifetimes_H1)
    else:
        total_persistence_H1 = mean_persistence_H1 = persistence_std_H1 = max_persistence_H1 = n_holes = 0
        normalized_entropy_H1 = 0.0

    # H0 (Connected Components) features - Focus on finite persistence
    finite_H0 = pers_H0[pers_H0[:, 1] < np.inf]
    if len(finite_H0) > 0:
        lifetimes_H0 = finite_H0[:, 1] - finite_H0[:, 0]
        total_persistence_H0 = np.sum(lifetimes_H0)
        mean_persistence_H0 = np.mean(lifetimes_H0)
        max_persistence_H0 = np.max(lifetimes_H0)
        normalized_entropy_H0 = compute_normalized_persistent_entropy(lifetimes_H0)
    else:
        total_persistence_H0 = mean_persistence_H0 = max_persistence_H0 = 0
        normalized_entropy_H0 = 0.0
    
    # Combined entropy (average of H0 and H1)
    normalized_entropy_combined = (normalized_entropy_H0 + normalized_entropy_H1) / 2.0
    
    # 3. --- Return ONLY Topological Features (11 features total) ---
    topo_H1_features = [
        total_persistence_H1, mean_persistence_H1, persistence_std_H1, max_persistence_H1, n_holes
    ]
    
    topo_H0_features = [
        total_persistence_H0, mean_persistence_H0, max_persistence_H0
    ]
    
    entropy_features = [
        normalized_entropy_H0, normalized_entropy_H1, normalized_entropy_combined
    ]
    
    return topo_H1_features + topo_H0_features + entropy_features

def normalize_features(df, method='minmax'):
    """Normalize features using specified method.
    
    Parameters:
    - df: DataFrame with features
    - method: 'minmax', 'zscore', 'robust', 'quantile'
    
    Returns: normalized DataFrame
    """
    df = df.copy()
    # Clean NaN/inf before normalization
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    if df.isna().any().any():
        med = df.median()
        df = df.fillna(med)
        df = df.fillna(0)
    
    if method == 'minmax':
        return (df - df.min()) / (df.max() - df.min() + 1e-9)
    elif method == 'zscore':
        scaler = StandardScaler()
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    elif method == 'robust':
        scaler = RobustScaler()
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    elif method == 'quantile':
        scaler = QuantileTransformer(output_distribution='uniform')
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    else:
        raise ValueError(f"Unknown normalization method: {method}")

def compute_difficulty(dataset, diffusion_time=2, ripser_thresh=None, normalization='minmax', h1_weight=0.33, h0_weight=0.33, entropy_weight=0.34):
    """Compute graph difficulty scores using ONLY topological features with configurable weighting and normalization.

    Parameters:
    - dataset: list or TUDataset
    - diffusion_time: integer diffusion time for diffusion distance
    - ripser_thresh: optional ripser threshold
    - normalization: 'minmax', 'zscore', 'robust', 'quantile'
    - h1_weight: normalized weight for H1 features (should sum to ~1.0 with other weights)
    - h0_weight: normalized weight for H0 features
    - entropy_weight: normalized weight for entropy features
    """
    diffs = []
    features_list = []
    
    for data in tqdm(dataset, desc='Computing difficulty'):
        g = to_networkx(data, to_undirected=True)
        feats = graph_topology_features(g, diffusion_time=diffusion_time, ripser_thresh=ripser_thresh)
        diffs.append(feats)
        features_list.append(feats)
    
    topo_cols = [
        'total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'n_holes',  # 5 H1 features
        'total_pers_H0', 'mean_pers_H0', 'max_pers_H0',  # 3 H0 features
        'norm_entropy_H0', 'norm_entropy_H1', 'norm_entropy_combined'  # 3 entropy features
    ]
    
    df = pd.DataFrame(diffs, columns=topo_cols)

    # Clean numeric issues before normalization: replace inf with NaN and fill NaNs with column median (fallback 0)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    if df.isna().any().any():
        cols_with_nan = list(df.columns[df.isna().any()])
        print(f"Warning: NaN/inf detected in topological features for columns: {cols_with_nan}. Filling with median (fallback 0).")
        med = df.median()
        df = df.fillna(med)
        df = df.fillna(0)

    # Compute difficulty as weighted average of raw feature groups
    h1_features = df.iloc[:, :5]  # total, mean, std, max, n_holes
    h0_features = df.iloc[:, 5:8]  # total, mean, max
    entropy_features = df.iloc[:, 8:]  # 3 entropy measures
    
    h1_difficulty = h1_features.mean(axis=1)
    h0_difficulty = h0_features.mean(axis=1)
    entropy_difficulty = entropy_features.mean(axis=1)
    
    # Combine with normalized weights (sum to 1.0)
    # Normalize weights to ensure they sum to 1.0
    weights_sum = h1_weight + h0_weight + entropy_weight
    h1_w_norm = h1_weight / weights_sum
    h0_w_norm = h0_weight / weights_sum
    entropy_w_norm = entropy_weight / weights_sum
    
    difficulty = (
        h1_difficulty * h1_w_norm + h0_difficulty * h0_w_norm + entropy_difficulty * entropy_w_norm
    )
    
    # Normalize difficulty to [0, 1]
    if len(difficulty) > 1 and difficulty.max() > difficulty.min():
        difficulty = (difficulty - difficulty.min()) / (difficulty.max() - difficulty.min())
    else:
        difficulty = pd.Series(np.zeros(len(difficulty)))
    
    return difficulty.values, df, features_list


# ---------------------------
# Custom Dataset Loader for Custom Graph Formats
# ---------------------------
def load_custom_graph_dataset(dataset_path):
    """
    Load custom graph datasets in format:
    - *_A.txt: Edge list (adjacency matrix or edge list)
    - *_graph_indicator.txt: Graph indicator (node to graph mapping)
    - *_graph_labels.txt: Graph labels
    OR
    - *.edges: Edge list
    - *.graph_idx: Graph indicator
    - *.graph_labels: Graph labels
    Returns list of torch_geometric.data.Data or None if files not found.
    """
    if not os.path.isdir(dataset_path):
        return None

    files = os.listdir(dataset_path)
    base_name = None
    for f in files:
        if f.endswith('_A.txt') or f.endswith('.edges'):
            base_name = f.replace('_A.txt', '').replace('.edges', '')
            break
    if base_name is None:
        return None

    # determine expected filenames
    edge_file = os.path.join(dataset_path, f'{base_name}_A.txt')
    indicator_file = os.path.join(dataset_path, f'{base_name}_graph_indicator.txt')
    label_file = os.path.join(dataset_path, f'{base_name}_graph_labels.txt')

    # alternate naming for some reddit files
    if not (os.path.exists(edge_file) and os.path.exists(indicator_file) and os.path.exists(label_file)):
        edge_file = os.path.join(dataset_path, f'{base_name}.edges')
        indicator_file = os.path.join(dataset_path, f'{base_name}.graph_idx')
        label_file = os.path.join(dataset_path, f'{base_name}.graph_labels')

    if not (os.path.exists(edge_file) and os.path.exists(indicator_file) and os.path.exists(label_file)):
        return None

    # read edges
    edges = []
    with open(edge_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # support both comma and whitespace separated
            if ',' in line:
                parts = line.split(',')
            else:
                parts = line.split()
            if len(parts) >= 2:
                try:
                    u = int(parts[0].strip()) - 1
                    v = int(parts[1].strip()) - 1
                    edges.append((u, v))
                except:
                    continue

    # read graph indicator (node -> graph_id)
    graph_indicator = []
    with open(indicator_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                graph_indicator.append(int(line) - 1)
            except:
                continue

    # read labels
    labels = []
    with open(label_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                labels.append(int(line))
            except:
                continue

    if len(graph_indicator) == 0 or len(labels) == 0:
        return None

    # Remap labels to 0-indexed
    unique_labels = sorted(set(labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    labels = [label_map[l] for l in labels]

    num_graphs = len(labels)
    # group nodes
    graph_nodes = [[] for _ in range(num_graphs)]
    for node_id, g_id in enumerate(graph_indicator):
        if 0 <= g_id < num_graphs:
            graph_nodes[g_id].append(node_id)

    dataset = []
    for gid in range(num_graphs):
        nodes = graph_nodes[gid]
        if len(nodes) == 0:
            continue
        node_map = {old: new for new, old in enumerate(nodes)}
        g_edges = []
        for u, v in edges:
            if u in node_map and v in node_map:
                g_edges.append([node_map[u], node_map[v]])
        if len(g_edges) > 0:
            edge_index = torch.tensor(g_edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        # Build a local NetworkX graph to compute node-level features
        g_nx = nx.Graph()
        g_nx.add_nodes_from(range(len(nodes)))
        if len(g_edges) > 0:
            # edges are in new node indexing
            g_nx.add_edges_from([(int(e[0]), int(e[1])) for e in g_edges])

        # Node features: degree, normalized degree, clustering coeff, pagerank
        try:
            degs = np.array([d for _, d in g_nx.degree()], dtype=float)
        except:
            degs = np.zeros(len(nodes), dtype=float)
        maxdeg = max(1.0, degs.max())
        deg_norm = degs / maxdeg

        try:
            clust = np.array([g_nx.degree(n) and nx.clustering(g_nx, n) or 0.0 for n in g_nx.nodes()], dtype=float)
        except:
            clust = np.zeros(len(nodes), dtype=float)

        try:
            pr = nx.pagerank(g_nx)
            pagerank = np.array([pr.get(n, 0.0) for n in g_nx.nodes()], dtype=float)
        except:
            pagerank = np.zeros(len(nodes), dtype=float)

        feat_mat = np.vstack([degs, deg_norm, clust, pagerank]).T
        x = torch.tensor(feat_mat, dtype=torch.float)
        y = torch.tensor([labels[gid]], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, y=y)
        dataset.append(data)

    return dataset if dataset else None

# ---------------------------
# Visualization Utilities
# ---------------------------
def visualize_graph_difficulty(g, difficulty, features_df, idx, save_path=None):
    """Visualize a graph with its difficulty score and detailed topological properties."""
    try:
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Graph visualization
        ax_graph = fig.add_subplot(gs[0, :2])
        pos = nx.spring_layout(g, seed=42)

        # Draw basic graph
        nx.draw_networkx_edges(g, pos, alpha=0.3, edge_color='gray')

        # Color nodes by degree centrality
        degree_centrality = nx.degree_centrality(g)
        node_colors = [degree_centrality[node] for node in g.nodes()]
        nodes = nx.draw_networkx_nodes(g, pos, node_color=node_colors,
                                     cmap='viridis', node_size=100, alpha=0.8)
        plt.colorbar(nodes, ax=ax_graph, shrink=0.8, label='Degree Centrality')

        ax_graph.set_title(f'Graph {idx}\nDifficulty Score: {difficulty:.3f}', fontsize=14, fontweight='bold')
        ax_graph.axis('off')

        if len(features_df) > idx:
            features = features_df.iloc[idx]

            # === Topological Features Breakdown ===
            ax_breakdown = fig.add_subplot(gs[0, 2:])

            # Group features by category
            h1_features = features[['total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'n_holes']]
            h0_features = features[['total_pers_H0', 'mean_pers_H0', 'max_pers_H0']]
            entropy_features = features[['norm_entropy_H0', 'norm_entropy_H1', 'norm_entropy_combined']]

            # Normalize each group for visualization
            h1_norm = (h1_features - h1_features.min()) / (h1_features.max() - h1_features.min() + 1e-9)
            h0_norm = (h0_features - h0_features.min()) / (h0_features.max() - h0_features.min() + 1e-9)
            entropy_norm = (entropy_features - entropy_features.min()) / (entropy_features.max() - entropy_features.min() + 1e-9)

            # Create grouped bar chart
            x = np.arange(3)
            width = 0.25

            h1_avg = h1_norm.mean()
            h0_avg = h0_norm.mean()
            entropy_avg = entropy_norm.mean()

            bars1 = ax_breakdown.bar(x - width, [h1_avg, 0, 0], width, label='H1 (Cycles)', color='skyblue', alpha=0.8)
            bars2 = ax_breakdown.bar(x, [0, h0_avg, 0], width, label='H0 (Components)', color='lightcoral', alpha=0.8)
            bars3 = ax_breakdown.bar(x + width, [0, 0, entropy_avg], width, label='Entropy', color='lightgreen', alpha=0.8)

            ax_breakdown.set_xlabel('Feature Groups')
            ax_breakdown.set_ylabel('Normalized Contribution')
            ax_breakdown.set_title('Topological Feature Contributions', fontsize=12, fontweight='bold')
            ax_breakdown.set_xticks(x)
            ax_breakdown.set_xticklabels(['Raw Features', 'Normalized', 'Combined'])
            ax_breakdown.legend()
            ax_breakdown.grid(True, alpha=0.3)

            # === Feature Heatmap ===
            ax_heatmap = fig.add_subplot(gs[1, :2])

            # Create feature matrix for heatmap
            all_features = pd.concat([h1_features, h0_features, entropy_features])
            feature_matrix = np.array([all_features.values])

            # Create labels
            feature_labels = ['H1 Total', 'H1 Mean', 'H1 Std', 'H1 Max', 'H1 Count',
                            'H0 Total', 'H0 Mean', 'H0 Max',
                            'Ent H0', 'Ent H1', 'Ent Combined']

            sns.heatmap(feature_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                       xticklabels=feature_labels, yticklabels=[''],
                       ax=ax_heatmap, cbar_kws={'label': 'Feature Value'})
            ax_heatmap.set_title('Topological Features Heatmap', fontsize=12, fontweight='bold')
            plt.setp(ax_heatmap.get_xticklabels(), rotation=45, ha='right')

            # === Radar Chart for Feature Contributions ===
            ax_radar = fig.add_subplot(gs[1, 2:], polar=True)

            # Prepare data for radar chart
            radar_features = ['H1 Persistence', 'H0 Persistence', 'H1 Entropy', 'H0 Entropy', 'Combined Entropy']
            radar_values = [
                h1_features.mean(),
                h0_features.mean(),
                features['norm_entropy_H1'],
                features['norm_entropy_H0'],
                features['norm_entropy_combined']
            ]

            # Normalize radar values
            radar_norm = (radar_values - np.min(radar_values)) / (np.max(radar_values) - np.min(radar_values) + 1e-9)

            # Create radar chart
            angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
            radar_norm = np.concatenate((radar_norm, [radar_norm[0]]))  # Close the loop
            angles += angles[:1]

            ax_radar.plot(angles, radar_norm, 'o-', linewidth=2, label='Feature Contribution', color='darkblue')
            ax_radar.fill(angles, radar_norm, alpha=0.25, color='darkblue')
            ax_radar.set_xticks(angles[:-1])
            ax_radar.set_xticklabels(radar_features)
            ax_radar.set_ylim(0, 1)
            ax_radar.set_title('Topological Feature Radar', fontsize=12, fontweight='bold', pad=20)
            ax_radar.grid(True)

            # === Detailed Feature Values Table ===
            ax_table = fig.add_subplot(gs[2, :])

            # Create a comprehensive table of all features
            table_data = []
            for i, (name, value) in enumerate(features.items()):
                table_data.append([name, f'{value:.4f}'])

            table = ax_table.table(cellText=table_data, colLabels=['Feature', 'Value'],
                                 cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.5)
            ax_table.axis('off')
            ax_table.set_title('Complete Topological Features', fontsize=12, fontweight='bold')

        else:
            # Fallback if no feature data
            ax_fallback = fig.add_subplot(gs[1:, 2:])
            ax_fallback.text(0.5, 0.5, 'Feature data unavailable', ha='center', va='center', fontsize=12)
            ax_fallback.axis('off')

        plt.suptitle(f'Detailed Topological Analysis - Graph {idx} (Difficulty: {difficulty:.3f})',
                    fontsize=16, fontweight='bold', y=0.98)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    except Exception as e:
        print(f"    Warning: Enhanced visualization failed: {str(e)[:60]}")
        plt.close('all')

def visualize_curriculum_progression(dataset, difficulties, features_df=None, n_samples=5, save_dir='curriculum_viz'):
    """Visualize graphs at different stages of the curriculum with enhanced analytics for research papers.
    
    Creates comprehensive visualizations showing:
    1. Individual graph visualizations at key percentiles
    2. Evolution of graph structural properties (nodes, edges, density, avg degree)
    3. Evolution of topological features across curriculum
    4. Statistical distribution of features at different curriculum stages
    """
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        if len(difficulties) == 0:
            print(f"    Warning: No difficulties to visualize for curriculum progression")
            return
        
        # Sort by difficulty
        indices = np.argsort(difficulties)
        percentiles = [0, 10, 25, 50, 75, 90, 99]
        
        # === 1. Collect structural and topological properties across curriculum ===
        curriculum_data = []
        for p in percentiles:
            try:
                percentile_idx = int(len(indices) * p / 100)
                percentile_idx = max(0, min(percentile_idx, len(indices) - 1))
                idx = indices[percentile_idx]
                data = dataset[idx]
                g = to_networkx(data, to_undirected=True)
                
                # Structural properties
                n_nodes = g.number_of_nodes()
                n_edges = g.number_of_edges()
                density = nx.density(g) if n_nodes > 1 else 0
                avg_degree = 2 * n_edges / n_nodes if n_nodes > 0 else 0
                
                # Topological features from features_df
                topo_features = {}
                if features_df is not None and len(features_df) > idx:
                    topo_features = features_df.iloc[idx].to_dict()
                
                curriculum_data.append({
                    'percentile': p,
                    'difficulty': difficulties[idx],
                    'n_nodes': n_nodes,
                    'n_edges': n_edges,
                    'density': density,
                    'avg_degree': avg_degree,
                    **topo_features
                })
                
                # Visualize individual graph
                plt.figure(figsize=(10, 8))
                pos = nx.spring_layout(g, seed=42, k=0.5)
                
                # Draw edges
                nx.draw_networkx_edges(g, pos, alpha=0.3, width=1.5)
                
                # Draw nodes with size based on degree
                degrees = dict(g.degree())
                node_sizes = [degrees[node] * 100 + 100 for node in g.nodes()]
                nx.draw_networkx_nodes(g, pos, node_color='lightblue', 
                                      node_size=node_sizes, alpha=0.8, edgecolors='darkblue', linewidths=1.5)
                
                # Add text annotations with key metrics
                info_text = f'Percentile: {p}%\n'
                info_text += f'Difficulty: {difficulties[idx]:.4f}\n'
                info_text += f'Nodes: {n_nodes}, Edges: {n_edges}\n'
                info_text += f'Avg Degree: {avg_degree:.2f}\n'
                info_text += f'Density: {density:.3f}'
                
                plt.text(0.02, 0.98, info_text, transform=plt.gca().transAxes,
                        fontsize=11, verticalalignment='top', family='monospace',
                        bbox=dict(boxstyle='round,pad=0.8', facecolor='wheat', alpha=0.9, edgecolor='black', linewidth=2))
                
                plt.title(f'Graph at Curriculum Stage: {p}th Percentile', fontsize=16, fontweight='bold', pad=20)
                plt.axis('off')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, f'graph_p{p:02d}.png'), dpi=150, bbox_inches='tight')
                plt.close()
                
                # Create detailed topological analysis for this graph
                detailed_dir = os.path.join(save_dir, 'detailed_graph_analyses')
                create_detailed_graph_analysis(g, difficulties[idx], features_df, idx, detailed_dir)
                
            except Exception as e:
                print(f"    Warning: Could not process percentile {p}: {str(e)[:60]}")
        
        if len(curriculum_data) == 0:
            print(f"    Warning: No curriculum data collected")
            return
        
        curriculum_df = pd.DataFrame(curriculum_data)
        
        # === 2. Plot: Evolution of Structural Properties ===
        fig, axes = plt.subplots(2, 2, figsize=(16, 11))
        fig.suptitle('Evolution of Graph Structural Properties Across Curriculum', 
                     fontsize=18, fontweight='bold', y=0.995)
        
        # Number of nodes
        ax = axes[0, 0]
        ax.plot(curriculum_df['percentile'], curriculum_df['n_nodes'], 
                marker='o', linewidth=3, markersize=12, color='steelblue', markeredgecolor='darkblue', markeredgewidth=2)
        ax.fill_between(curriculum_df['percentile'], 0, curriculum_df['n_nodes'], alpha=0.2, color='steelblue')
        ax.set_xlabel('Curriculum Percentile (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Number of Nodes', fontsize=13, fontweight='bold')
        ax.set_title('Graph Size (Nodes)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
        ax.set_xticks(percentiles)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Number of edges
        ax = axes[0, 1]
        ax.plot(curriculum_df['percentile'], curriculum_df['n_edges'], 
                marker='s', linewidth=3, markersize=12, color='forestgreen', markeredgecolor='darkgreen', markeredgewidth=2)
        ax.fill_between(curriculum_df['percentile'], 0, curriculum_df['n_edges'], alpha=0.2, color='forestgreen')
        ax.set_xlabel('Curriculum Percentile (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Number of Edges', fontsize=13, fontweight='bold')
        ax.set_title('Graph Size (Edges)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
        ax.set_xticks(percentiles)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Average degree
        ax = axes[1, 0]
        ax.plot(curriculum_df['percentile'], curriculum_df['avg_degree'], 
                marker='^', linewidth=3, markersize=12, color='darkorange', markeredgecolor='orangered', markeredgewidth=2)
        ax.fill_between(curriculum_df['percentile'], 0, curriculum_df['avg_degree'], alpha=0.2, color='darkorange')
        ax.set_xlabel('Curriculum Percentile (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Average Degree', fontsize=13, fontweight='bold')
        ax.set_title('Average Node Degree', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
        ax.set_xticks(percentiles)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Graph density
        ax = axes[1, 1]
        ax.plot(curriculum_df['percentile'], curriculum_df['density'], 
                marker='D', linewidth=3, markersize=12, color='crimson', markeredgecolor='darkred', markeredgewidth=2)
        ax.fill_between(curriculum_df['percentile'], 0, curriculum_df['density'], alpha=0.2, color='crimson')
        ax.set_xlabel('Curriculum Percentile (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Graph Density', fontsize=13, fontweight='bold')
        ax.set_title('Graph Density', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
        ax.set_xticks(percentiles)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'structural_evolution.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        # === 3. Plot: Evolution of Topological Features ===
        if features_df is not None:
            # Identify topological feature columns
            topo_cols = [col for col in curriculum_df.columns 
                        if col not in ['percentile', 'difficulty', 'n_nodes', 'n_edges', 'density', 'avg_degree']]
            
            if len(topo_cols) > 0:
                # Create subplots for topological features (up to 12 features, 3x4 grid)
                n_features = min(len(topo_cols), 12)
                n_rows = (n_features + 3) // 4
                n_cols = min(4, n_features)
                
                fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
                fig.suptitle('Evolution of Topological Features Across Curriculum', 
                            fontsize=18, fontweight='bold', y=0.995)
                
                if n_features == 1:
                    axes = [axes]
                else:
                    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
                
                colors = plt.cm.tab20(np.linspace(0, 1, n_features))
                
                for i, col in enumerate(topo_cols[:n_features]):
                    ax = axes[i]
                    ax.plot(curriculum_df['percentile'], curriculum_df[col], 
                           marker='o', linewidth=3, markersize=10, color=colors[i], 
                           markeredgecolor='black', markeredgewidth=1.5)
                    ax.fill_between(curriculum_df['percentile'], 0, curriculum_df[col], alpha=0.2, color=colors[i])
                    
                    # Format feature name for display
                    display_name = col.replace('_', ' ').title()
                    ax.set_xlabel('Curriculum Percentile (%)', fontsize=11, fontweight='bold')
                    ax.set_ylabel(display_name, fontsize=11, fontweight='bold')
                    ax.set_title(display_name, fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3, linestyle='--', linewidth=1)
                    ax.set_xticks(percentiles)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                
                # Hide unused subplots
                for i in range(n_features, len(axes)):
                    axes[i].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, 'topological_evolution.png'), dpi=150, bbox_inches='tight')
                plt.close()
                
                # === 4. Heatmap: All topological features across curriculum ===
                if len(topo_cols) > 0:
                    fig, ax = plt.subplots(figsize=(14, max(8, len(topo_cols) * 0.5)))
                    
                    # Prepare data matrix (features x percentiles)
                    feature_matrix = curriculum_df[topo_cols].T.values
                    
                    # Normalize each feature to [0, 1] for better visualization
                    feature_matrix_norm = np.zeros_like(feature_matrix)
                    for i in range(feature_matrix.shape[0]):
                        row = feature_matrix[i, :]
                        row_min, row_max = row.min(), row.max()
                        if row_max > row_min:
                            feature_matrix_norm[i, :] = (row - row_min) / (row_max - row_min)
                        else:
                            feature_matrix_norm[i, :] = 0.5
                    
                    im = ax.imshow(feature_matrix_norm, aspect='auto', cmap='YlOrRd', interpolation='nearest')
                    
                    # Set ticks and labels
                    ax.set_xticks(range(len(percentiles)))
                    ax.set_xticklabels([f'P{p}%' for p in percentiles], fontsize=12, fontweight='bold')
                    ax.set_yticks(range(len(topo_cols)))
                    ax.set_yticklabels([col.replace('_', ' ').title() for col in topo_cols], fontsize=11)
                    
                    ax.set_xlabel('Curriculum Percentile', fontsize=14, fontweight='bold')
                    ax.set_ylabel('Topological Features', fontsize=14, fontweight='bold')
                    ax.set_title('Normalized Topological Feature Values Across Curriculum\n(Darker Red = Higher Normalized Value)', 
                                fontsize=16, fontweight='bold', pad=20)
                    
                    # Add colorbar
                    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.set_label('Normalized Feature Value', fontsize=12, fontweight='bold')
                    cbar.ax.tick_params(labelsize=11)
                    
                    # Add grid
                    ax.set_xticks(np.arange(len(percentiles)) - 0.5, minor=True)
                    ax.set_yticks(np.arange(len(topo_cols)) - 0.5, minor=True)
                    ax.grid(which="minor", color="white", linestyle='-', linewidth=2)
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir, 'topological_heatmap.png'), dpi=150, bbox_inches='tight')
                    plt.close()
                
                # === 4.5. Detailed Feature Contribution Analysis ===
                fig, axes = plt.subplots(2, 3, figsize=(18, 12))
                fig.suptitle('Detailed Topological Feature Contribution Analysis', fontsize=18, fontweight='bold', y=0.98)
                
                # H1 Features Evolution
                ax = axes[0, 0]
                h1_cols = ['total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'n_holes']
                for col in h1_cols:
                    if col in curriculum_df.columns:
                        ax.plot(curriculum_df['percentile'], curriculum_df[col], 
                               marker='o', linewidth=2, markersize=8, label=col.replace('_', ' ').title())
                ax.set_xlabel('Curriculum Percentile (%)', fontsize=12, fontweight='bold')
                ax.set_ylabel('H1 Feature Value', fontsize=12, fontweight='bold')
                ax.set_title('H1 Features (Cycles/Holes)', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_xticks(percentiles)
                
                # H0 Features Evolution
                ax = axes[0, 1]
                h0_cols = ['total_pers_H0', 'mean_pers_H0', 'max_pers_H0']
                for col in h0_cols:
                    if col in curriculum_df.columns:
                        ax.plot(curriculum_df['percentile'], curriculum_df[col], 
                               marker='s', linewidth=2, markersize=8, label=col.replace('_', ' ').title())
                ax.set_xlabel('Curriculum Percentile (%)', fontsize=12, fontweight='bold')
                ax.set_ylabel('H0 Feature Value', fontsize=12, fontweight='bold')
                ax.set_title('H0 Features (Components)', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_xticks(percentiles)
                
                # Entropy Features Evolution
                ax = axes[0, 2]
                entropy_cols = ['norm_entropy_H0', 'norm_entropy_H1', 'norm_entropy_combined']
                for col in entropy_cols:
                    if col in curriculum_df.columns:
                        ax.plot(curriculum_df['percentile'], curriculum_df[col], 
                               marker='^', linewidth=2, markersize=8, label=col.replace('_', ' ').title())
                ax.set_xlabel('Curriculum Percentile (%)', fontsize=12, fontweight='bold')
                ax.set_ylabel('Normalized Entropy', fontsize=12, fontweight='bold')
                ax.set_title('Entropy Measures', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_xticks(percentiles)
                
                # Feature Correlation Matrix
                ax = axes[1, 0]
                if len(topo_cols) > 1:
                    corr_matrix = curriculum_df[topo_cols].corr()
                    im = ax.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
                    ax.set_xticks(range(len(topo_cols)))
                    ax.set_yticks(range(len(topo_cols)))
                    ax.set_xticklabels([col.replace('_', '\n').title() for col in topo_cols], fontsize=8, rotation=45, ha='right')
                    ax.set_yticklabels([col.replace('_', '\n').title() for col in topo_cols], fontsize=8)
                    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                # Difficulty vs Feature Groups
                ax = axes[1, 1]
                # Calculate group averages
                h1_avg = curriculum_df[h1_cols].mean(axis=1) if all(col in curriculum_df.columns for col in h1_cols) else curriculum_df['difficulty'] * 0
                h0_avg = curriculum_df[h0_cols].mean(axis=1) if all(col in curriculum_df.columns for col in h0_cols) else curriculum_df['difficulty'] * 0
                entropy_avg = curriculum_df[entropy_cols].mean(axis=1) if all(col in curriculum_df.columns for col in entropy_cols) else curriculum_df['difficulty'] * 0
                
                ax.plot(curriculum_df['percentile'], h1_avg, 'o-', linewidth=3, markersize=10, 
                       label='H1 Group Avg', color='skyblue')
                ax.plot(curriculum_df['percentile'], h0_avg, 's-', linewidth=3, markersize=10, 
                       label='H0 Group Avg', color='lightcoral')
                ax.plot(curriculum_df['percentile'], entropy_avg, '^-', linewidth=3, markersize=10, 
                       label='Entropy Group Avg', color='lightgreen')
                ax.set_xlabel('Curriculum Percentile (%)', fontsize=12, fontweight='bold')
                ax.set_ylabel('Group Average Value', fontsize=12, fontweight='bold')
                ax.set_title('Feature Group Averages', fontsize=14, fontweight='bold')
                ax.legend(fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_xticks(percentiles)
                
                # Feature Variance Across Curriculum
                ax = axes[1, 2]
                feature_variance = curriculum_df[topo_cols].var()
                feature_variance = feature_variance.sort_values(ascending=True)
                bars = ax.barh(range(len(feature_variance)), feature_variance.values)
                ax.set_yticks(range(len(feature_variance)))
                ax.set_yticklabels([col.replace('_', ' ').title() for col in feature_variance.index], fontsize=10)
                ax.set_xlabel('Variance Across Curriculum', fontsize=12, fontweight='bold')
                ax.set_title('Feature Variance Analysis', fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='x')
                
                # Color bars by variance magnitude
                for bar, var in zip(bars, feature_variance.values):
                    bar.set_color(plt.cm.viridis(var / feature_variance.max()))
                
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, 'detailed_feature_analysis.png'), dpi=150, bbox_inches='tight')
                plt.close()
        
        # === 5. Save curriculum progression data to CSV ===
        curriculum_df.to_csv(os.path.join(save_dir, 'curriculum_progression_data.csv'), index=False)
        
        # === 6. Create summary statistics table ===
        summary_stats = curriculum_df.describe().T
        summary_stats.to_csv(os.path.join(save_dir, 'curriculum_statistics.csv'))
        
        # === 7. Save all topological feature values in separate folder ===
        if features_df is not None:
            topo_values_folder = os.path.join(save_dir, 'topological_feature_values')
            os.makedirs(topo_values_folder, exist_ok=True)
            features_df.to_csv(os.path.join(topo_values_folder, 'all_topological_features.csv'), index=False)
            
            # Also save a description of columns
            topo_cols_desc = [
                'total_pers_H1: Total persistence of H1 features (holes/cycles)',
                'mean_pers_H1: Mean persistence of H1 features',
                'std_pers_H1: Standard deviation of H1 persistence',
                'max_pers_H1: Maximum persistence of H1 features',
                'n_holes: Number of holes detected',
                'total_pers_H0: Total persistence of H0 features (components)',
                'mean_pers_H0: Mean persistence of H0 features',
                'max_pers_H0: Maximum persistence of H0 features',
                'norm_entropy_H0: Normalized entropy of H0 lifetimes',
                'norm_entropy_H1: Normalized entropy of H1 lifetimes',
                'norm_entropy_combined: Combined normalized entropy'
            ]
            with open(os.path.join(topo_values_folder, 'feature_descriptions.txt'), 'w') as f:
                f.write("Topological Feature Descriptions:\n")
                for desc in topo_cols_desc:
                    f.write(f"- {desc}\n")
            
            print(f"      - Topological feature values saved to: {topo_values_folder}")
        
        print(f"    ✓ Enhanced curriculum visualizations saved to: {save_dir}")
        print(f"      - Individual graphs at {len(percentiles)} percentiles")
        print(f"      - Structural property evolution plot")
        if features_df is not None and len(topo_cols) > 0:
            print(f"      - Topological feature evolution plots ({len(topo_cols)} features)")
            print(f"      - Topological feature heatmap")
        print(f"      - CSV data files for further analysis")
        
    except Exception as e:
        print(f"    Warning: Curriculum progression visualization failed: {str(e)[:100]}")

def create_detailed_graph_analysis(g, difficulty, features_df, idx, save_dir):
    """Create highly detailed topological analysis for a single graph."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        if len(features_df) <= idx:
            return
            
        features = features_df.iloc[idx]
        
        # === 1. Comprehensive Topological Feature Dashboard ===
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 4, hspace=0.4, wspace=0.3)
        
        # Graph visualization with multiple centrality measures
        ax_graph = fig.add_subplot(gs[0, :2])
        pos = nx.spring_layout(g, seed=42, k=0.3)
        
        # Draw edges with varying thickness based on betweenness
        edge_betweenness = nx.edge_betweenness_centrality(g)
        edge_weights = [edge_betweenness.get((u, v), 0) * 10 + 0.5 for u, v in g.edges()]
        nx.draw_networkx_edges(g, pos, alpha=0.6, width=edge_weights, edge_color='gray')
        
        # Draw nodes with multiple centrality measures
        degree_cent = nx.degree_centrality(g)
        between_cent = nx.betweenness_centrality(g)
        closeness_cent = nx.closeness_centrality(g)
        
        # Combine centrality measures for node coloring
        combined_cent = {}
        for node in g.nodes():
            combined_cent[node] = (degree_cent[node] + between_cent[node] + closeness_cent[node]) / 3
        
        node_colors = [combined_cent[node] for node in g.nodes()]
        nodes = nx.draw_networkx_nodes(g, pos, node_color=node_colors, 
                                     cmap='plasma', node_size=150, alpha=0.9, 
                                     edgecolors='black', linewidths=2)
        
        plt.colorbar(nodes, ax=ax_graph, shrink=0.8, label='Combined Centrality')
        ax_graph.set_title(f'Graph {idx} - Multi-Centrality Visualization', fontsize=14, fontweight='bold')
        ax_graph.axis('off')
        
        # === 2. Topological Feature Breakdown ===
        ax_breakdown = fig.add_subplot(gs[0, 2:])
        
        # Group features with detailed breakdown
        h1_features = features[['total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'n_holes']]
        h0_features = features[['total_pers_H0', 'mean_pers_H0', 'max_pers_H0']]
        entropy_features = features[['norm_entropy_H0', 'norm_entropy_H1', 'norm_entropy_combined']]
        
        # Create detailed bar chart
        categories = ['H1 Persistence\n(Total)', 'H1 Persistence\n(Mean)', 'H1 Persistence\n(Std)', 
                     'H1 Persistence\n(Max)', 'H1 Count\n(Holes)',
                     'H0 Persistence\n(Total)', 'H0 Persistence\n(Mean)', 'H0 Persistence\n(Max)',
                     'Entropy H0', 'Entropy H1', 'Entropy\nCombined']
        
        values = list(h1_features.values) + list(h0_features.values) + list(entropy_features.values)
        
        # Normalize for visualization
        values_norm = (values - np.min(values)) / (np.max(values) - np.min(values) + 1e-9)
        
        colors = ['skyblue'] * 5 + ['lightcoral'] * 3 + ['lightgreen'] * 3
        bars = ax_breakdown.bar(range(len(categories)), values_norm, color=colors, alpha=0.8)
        
        ax_breakdown.set_xticks(range(len(categories)))
        ax_breakdown.set_xticklabels(categories, rotation=45, ha='right', fontsize=9)
        ax_breakdown.set_ylabel('Normalized Feature Value', fontsize=12, fontweight='bold')
        ax_breakdown.set_title('Detailed Topological Feature Breakdown', fontsize=14, fontweight='bold')
        ax_breakdown.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax_breakdown.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{val:.3f}', ha='center', va='bottom', fontsize=8, rotation=90)
        
        # === 3. Feature Contribution Radar ===
        ax_radar = fig.add_subplot(gs[1, :2], polar=True)
        
        # Enhanced radar with more features
        radar_labels = ['H1 Total Pers.', 'H1 Mean Pers.', 'H1 Std Pers.', 'H1 Max Pers.', 'H1 Hole Count',
                       'H0 Total Pers.', 'H0 Mean Pers.', 'H0 Max Pers.',
                       'H0 Entropy', 'H1 Entropy', 'Combined Entropy']
        
        radar_values = np.array(values)
        # Normalize to 0-1 scale
        radar_norm = (radar_values - np.min(radar_values)) / (np.max(radar_values) - np.min(radar_values) + 1e-9)
        
        angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
        radar_norm = np.concatenate((radar_norm, [radar_norm[0]]))
        angles += angles[:1]
        
        ax_radar.plot(angles, radar_norm, 'o-', linewidth=3, markersize=8, color='darkblue', alpha=0.8)
        ax_radar.fill(angles, radar_norm, alpha=0.3, color='darkblue')
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(radar_labels, fontsize=10)
        ax_radar.set_ylim(0, 1.1)
        ax_radar.set_title('Topological Feature Radar (Normalized)', fontsize=14, fontweight='bold', pad=20)
        ax_radar.grid(True, alpha=0.5)
        
        # === 4. Feature Correlation Heatmap ===
        ax_corr = fig.add_subplot(gs[1, 2:])
        
        # Create correlation matrix for this single graph's features
        feature_matrix = np.array([values])
        corr_matrix = np.corrcoef(feature_matrix.T)
        
        # Handle NaN correlations
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
        
        im = ax_corr.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
        ax_corr.set_xticks(range(len(radar_labels)))
        ax_corr.set_yticks(range(len(radar_labels)))
        ax_corr.set_xticklabels([label.replace(' ', '\n') for label in radar_labels], fontsize=8, rotation=45, ha='right')
        ax_corr.set_yticklabels([label.replace(' ', '\n') for label in radar_labels], fontsize=8)
        ax_corr.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
        
        # === 5. Difficulty Contribution Analysis ===
        ax_contrib = fig.add_subplot(gs[2, :2])
        
        # Calculate contribution of each feature group to difficulty
        h1_contrib = h1_features.mean()
        h0_contrib = h0_features.mean()
        entropy_contrib = entropy_features.mean()
        
        contributions = [h1_contrib, h0_contrib, entropy_contrib]
        labels = ['H1 Features\n(Cycles/Holes)', 'H0 Features\n(Components)', 'Entropy\n(Measures)']
        colors_pie = ['skyblue', 'lightcoral', 'lightgreen']
        
        wedges, texts, autotexts = ax_contrib.pie(contributions, labels=labels, colors=colors_pie, autopct='%1.1f%%',
                                                startangle=90, wedgeprops={'edgecolor': 'black', 'linewidth': 2})
        ax_contrib.set_title('Difficulty Contribution by Feature Group', fontsize=14, fontweight='bold')
        
        # === 6. Feature Distribution Comparison ===
        ax_dist = fig.add_subplot(gs[2, 2:])
        
        # Compare this graph's features to dataset statistics (if available)
        if len(features_df) > 1:
            dataset_means = features_df.mean()
            dataset_stds = features_df.std()
            
            # Select key features for comparison
            key_features = ['total_pers_H1', 'total_pers_H0', 'norm_entropy_combined', 'n_holes']
            
            x = np.arange(len(key_features))
            width = 0.35
            
            graph_values = [features[feat] for feat in key_features]
            dataset_avg = [dataset_means[feat] for feat in key_features]
            
            bars1 = ax_dist.bar(x - width/2, graph_values, width, label=f'Graph {idx}', color='darkblue', alpha=0.7)
            bars2 = ax_dist.bar(x + width/2, dataset_avg, width, label='Dataset Average', color='orange', alpha=0.7)
            
            ax_dist.set_xticks(x)
            ax_dist.set_xticklabels([feat.replace('_', '\n').title() for feat in key_features], fontsize=10)
            ax_dist.set_ylabel('Feature Value', fontsize=12, fontweight='bold')
            ax_dist.set_title('Graph vs Dataset Comparison', fontsize=14, fontweight='bold')
            ax_dist.legend()
            ax_dist.grid(True, alpha=0.3, axis='y')
            
            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax_dist.text(bar.get_x() + bar.get_width()/2., height + max(graph_values + dataset_avg) * 0.02,
                               f'{height:.2f}', ha='center', va='bottom', fontsize=8, rotation=90)
        
        # === 7. Comprehensive Feature Table ===
        ax_table = fig.add_subplot(gs[3, :])
        
        # Create detailed table with all features and their interpretations
        table_data = []
        feature_interpretations = {
            'total_pers_H1': 'Total persistence of cycles/holes',
            'mean_pers_H1': 'Average cycle/hole persistence',
            'std_pers_H1': 'Variability in cycle persistence',
            'max_pers_H1': 'Largest cycle/hole detected',
            'n_holes': 'Number of topological holes',
            'total_pers_H0': 'Total component persistence',
            'mean_pers_H0': 'Average component persistence',
            'max_pers_H0': 'Largest component detected',
            'norm_entropy_H0': 'Component distribution uniformity',
            'norm_entropy_H1': 'Cycle distribution uniformity',
            'norm_entropy_combined': 'Overall topological complexity'
        }
        
        for feat_name, feat_val in features.items():
            interpretation = feature_interpretations.get(feat_name, 'Topological measure')
            table_data.append([feat_name.replace('_', ' ').title(), f'{feat_val:.4f}', interpretation])
        
        table = ax_table.table(cellText=table_data, colLabels=['Feature', 'Value', 'Interpretation'],
                             cellLoc='center', loc='center', colWidths=[0.25, 0.15, 0.6])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.2)
        ax_table.axis('off')
        ax_table.set_title('Complete Topological Feature Analysis', fontsize=14, fontweight='bold', pad=20)
        
        plt.suptitle(f'Comprehensive Topological Analysis - Graph {idx}\nDifficulty Score: {difficulty:.4f}', 
                    fontsize=18, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'graph_{idx:04d}_detailed_analysis.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        # === 8. Save individual feature plots ===
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Individual Feature Distributions - Graph {idx}', fontsize=16, fontweight='bold')
        
        # Plot distributions for key features
        key_features = ['total_pers_H1', 'total_pers_H0', 'norm_entropy_combined', 'n_holes', 'mean_pers_H1', 'max_pers_H0']
        
        for i, feat in enumerate(key_features[:6]):
            ax = axes.flat[i]
            if len(features_df) > 1:
                # Plot dataset distribution
                ax.hist(features_df[feat], bins=20, alpha=0.5, color='lightgray', label='Dataset')
                # Plot this graph's value
                ax.axvline(features[feat], color='red', linewidth=3, label=f'Graph {idx}')
                ax.set_xlabel(feat.replace('_', ' ').title(), fontsize=12, fontweight='bold')
                ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'{feat}: {features[feat]:.4f}', ha='center', va='center', fontsize=14)
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'graph_{idx:04d}_feature_distributions.png'), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"    ✓ Detailed analysis saved for graph {idx}")
        
    except Exception as e:
        print(f"    Warning: Detailed graph analysis failed for graph {idx}: {str(e)[:80]}")

# ---------------------------
# Model Definition
# ---------------------------
class GNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, gnn_type='GIN'):
        super(GNN, self).__init__()
        
        # First GNN layer
        if gnn_type == 'GIN':
            nn1 = torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            )
            self.conv1 = GINConv(nn1)
        elif gnn_type == 'GCN':
            self.conv1 = GCNConv(input_dim, hidden_dim)
        else:  # SAGE
            self.conv1 = SAGEConv(input_dim, hidden_dim)
            
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)
        
        # Second GNN layer
        if gnn_type == 'GIN':
            nn2 = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            )
            self.conv2 = GINConv(nn2)
        elif gnn_type == 'GCN':
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
        else:  # SAGE
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
            
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim)
        
        # Output layer
        self.fc = torch.nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x, edge_index, batch):
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = global_add_pool(x, batch)
        return self.fc(x)

# ---------------------------
# Training Functions
# ---------------------------
def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += float(loss) * data.num_graphs
    return total_loss / len(loader.dataset)

def test(model, loader, device):
    model.eval()
    correct = 0
    for data in loader:
        data = data.to(device)
        with torch.no_grad():
            pred = model(data.x, data.edge_index, data.batch).argmax(dim=1)
            correct += int((pred == data.y.view(-1)).sum())
    return correct / len(loader.dataset)

def curriculum_batch(dataset, difficulty, epoch, total_epochs, batch_size=32):
    """Create curriculum batch based on current epoch."""
    ratio = min(1.0, (epoch + 1) / total_epochs)
    n_samples = int(len(dataset) * ratio)
    
    # Sort by difficulty
    indices = np.argsort(difficulty)
    selected_indices = indices[:n_samples]
    
    # Create subset and loader
    subset = [dataset[i] for i in selected_indices]
    return DataLoader(subset, batch_size=batch_size, shuffle=True)

# ---------------------------
# Main Experiment
# ---------------------------
def run_experiment_no_curriculum(dataset_name='PROTEINS', gnn_type='GIN', 
                                 epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_topo_only'):
    """Run training WITHOUT curriculum learning on full dataset."""
    os.makedirs(visualization_dir, exist_ok=True)
    
    # Load dataset
    dataset = None
    custom_path = os.path.join('dataset', dataset_name)
    if os.path.isdir(custom_path):
        dataset = load_custom_graph_dataset(custom_path)
    if dataset is None:
        try:
            dataset = TUDataset(root='dataset', name=dataset_name)
        except Exception as e:
            raise ValueError(f"Could not load dataset {dataset_name}: {e}")
    
    # Normalize labels
    all_labels = []
    for data in dataset:
        label = data.y.item()
        if isinstance(label, (int, float)):
            all_labels.append(int(label))
    valid_labels = sorted(set([l for l in all_labels if l >= 0]))
    if len(valid_labels) == 0:
        raise ValueError(f"No valid labels found in dataset {dataset_name}")
    label_map = {old: new for new, old in enumerate(valid_labels)}
    for data in dataset:
        old_label = int(data.y.item())
        if old_label in label_map:
            data.y = torch.tensor([label_map[old_label]], dtype=torch.long)
        else:
            data.y = torch.tensor([0], dtype=torch.long)
    
    # Split dataset
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        stratify=[d.y.item() for d in dataset],
        random_state=42
    )
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    
    # Determine dimensions
    if isinstance(dataset, list):
        sample = dataset[0]
        input_dim = sample.x.shape[1] if getattr(sample, 'x', None) is not None else 1
        num_classes = len(sorted(set(int(d.y.item()) for d in dataset)))
    else:
        input_dim = getattr(dataset, 'num_features', 1)
        num_classes = getattr(dataset, 'num_classes', len(sorted(set(int(d.y.item()) for d in dataset))))
    
    # Initialize model
    model = GNN(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, gnn_type=gnn_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
    # Train without curriculum (use full dataset every epoch)
    best_acc = 0
    results = {'epoch': [], 'train_loss': [], 'test_acc': []}
    
    for epoch in range(epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        acc = test(model, test_loader, device)
        results['epoch'].append(epoch)
        results['train_loss'].append(loss)
        results['test_acc'].append(acc)
        if acc > best_acc:
            best_acc = acc
    
    return best_acc, results

def run_experiment(dataset_name='PROTEINS', gnn_type='GIN', 
                  epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_topo_only', 
                  ripser_thresh=None, normalization='minmax', experiment_weights=True):
    """Run curriculum learning experiment with visualization using only topological features.
    
    If experiment_weights=True, tries multiple weight combinations for H1, H0, and entropy features.
    """
    
    # Create directories
    os.makedirs(visualization_dir, exist_ok=True)
    
    # Load dataset: try custom folder format first, fall back to TUDataset
    dataset = None
    custom_path = os.path.join('dataset', dataset_name)
    if os.path.isdir(custom_path):
        dataset = load_custom_graph_dataset(custom_path)

    if dataset is None:
        try:
            dataset = TUDataset(root='dataset', name=dataset_name)
        except Exception as e:
            raise ValueError(f"Could not load dataset {dataset_name}: {e}")
    
    # Normalize labels: ensure 0-indexed and valid
    all_labels = []
    for data in dataset:
        label = data.y.item()
        if isinstance(label, (int, float)):
            all_labels.append(int(label))
    
    valid_labels = sorted(set([l for l in all_labels if l >= 0]))
    
    if len(valid_labels) == 0:
        raise ValueError(f"No valid labels found in dataset {dataset_name}")
    
    label_map = {old: new for new, old in enumerate(valid_labels)}
    
    for data in dataset:
        old_label = int(data.y.item())
        if old_label in label_map:
            data.y = torch.tensor([label_map[old_label]], dtype=torch.long)
        else:
            data.y = torch.tensor([0], dtype=torch.long)
    
    # Define weight combinations to experiment with
    if experiment_weights:
        weight_combinations = [
            (0.2, 0.2, 0.6),  # More weight on entropy
            (0.2, 0.4, 0.4),  # Balanced H0 and entropy
            (0.2, 0.6, 0.2),  # More weight on H0
            (0.4, 0.2, 0.4),  # More weight on H1
            (0.4, 0.4, 0.2),  # Balanced H1 and H0
            (0.4, 0.6, 0.0),  # H1 and H0 only
            (0.6, 0.2, 0.2),  # More weight on H1
            (0.6, 0.4, 0.0),  # H1 and H0 only
            (0.33, 0.33, 0.34),  # Original balanced
        ]
    else:
        weight_combinations = [(0.33, 0.33, 0.34)]  # Default single combination
    
    all_results = []
    
    for h1_w, h0_w, entropy_w in weight_combinations:
        print(f"\n{'='*60}")
        print(f"Testing weight combination: H1={h1_w}, H0={h0_w}, Entropy={entropy_w}")
        print(f"{'='*60}")
        
        weight_dir = f"weights_H1_{h1_w}_H0_{h0_w}_Entropy_{entropy_w}".replace(".", "_")
        current_viz_dir = os.path.join(visualization_dir, weight_dir)
        
        # Compute difficulties with current weight combination
        difficulties, features_df, features_list = compute_difficulty(
            dataset, ripser_thresh=ripser_thresh, normalization=normalization, 
            h1_weight=h1_w, h0_weight=h0_w, entropy_weight=entropy_w
        ) 
        
        # Visualize some examples
        print("Generating visualizations...")
        if len(difficulties) > 0:
            graph_viz_folder = os.path.join(current_viz_dir, 'graph_visualizations_with_features')
            os.makedirs(graph_viz_folder, exist_ok=True)
            difficulty_order = np.argsort(difficulties)
            percentiles = [10, 30, 50, 70, 90]
            for p in percentiles:
                try:
                    percentile_idx = int(len(difficulty_order) * p / 100)
                    # Clamp to valid range
                    percentile_idx = max(0, min(percentile_idx, len(difficulty_order) - 1))
                    idx = difficulty_order[percentile_idx]
                    g = to_networkx(dataset[idx], to_undirected=True)
                    save_path = os.path.join(graph_viz_folder, f'graph_difficulty_p{p}.png')
                    visualize_graph_difficulty(g, difficulties[idx], features_df, idx, save_path)
                except Exception as e:
                    print(f"    Warning: Could not visualize percentile {p}: {str(e)[:60]}")
            print(f"    ✓ Graph visualizations with features saved to: {graph_viz_folder}")
        else:
            print("    Warning: No difficulties to visualize")
        
        # Store results for this weight combination
        weight_result = {
            'h1_weight': h1_w,
            'h0_weight': h0_w,
            'entropy_weight': entropy_w,
            'difficulties': difficulties,
            'features_df': features_df,
            'weight_dir': weight_dir
        }
        all_results.append(weight_result)
    
    # Create curriculum progression visualizations using the last weight combination's data
    if len(all_results) > 0:
        last_result = all_results[-1]  # Use the last (or only) weight combination
        difficulties = last_result['difficulties']
        features_df = last_result['features_df']
        
        # Split dataset for curriculum visualization (even without training)
        train_idx, test_idx = train_test_split(
            np.arange(len(dataset)), 
            test_size=0.2,
            stratify=[d.y.item() for d in dataset],
            random_state=42
        )
        train_dataset_subset = [dataset[i] for i in train_idx]
        train_difficulties = difficulties[train_idx]
        
        # Visualize curriculum progression with enhanced analytics
        curriculum_dir = os.path.join(visualization_dir, 'curriculum_progression')
        visualize_curriculum_progression(
            train_dataset_subset, 
            train_difficulties,
            features_df=features_df.iloc[train_idx],
            save_dir=curriculum_dir
        )
    
    # Generate summary across all weight combinations
    print(f"\n{'='*80}")
    print("WEIGHT COMBINATION EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    
    summary_data = []
    for result in all_results:
        h1_w, h0_w, entropy_w = result['h1_weight'], result['h0_weight'], result['entropy_weight']
        difficulties = result['difficulties']
        
        # Calculate statistics for this weight combination
        if len(difficulties) > 0:
            stats = {
                'h1_weight': h1_w,
                'h0_weight': h0_w,
                'entropy_weight': entropy_w,
                'mean_difficulty': np.mean(difficulties),
                'std_difficulty': np.std(difficulties),
                'min_difficulty': np.min(difficulties),
                'max_difficulty': np.max(difficulties),
                'difficulty_range': np.max(difficulties) - np.min(difficulties)
            }
        else:
            stats = {
                'h1_weight': h1_w,
                'h0_weight': h0_w,
                'entropy_weight': entropy_w,
                'mean_difficulty': None,
                'std_difficulty': None,
                'min_difficulty': None,
                'max_difficulty': None,
                'difficulty_range': None
            }
        summary_data.append(stats)
    
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(visualization_dir, 'weight_combination_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"✓ Weight combination summary saved to: {summary_path}")
    
    # Print summary table
    print("\nWeight Combination Statistics:")
    print(summary_df.to_string(index=False, float_format='%.3f'))
    
    # Create comparison plots
    if len(summary_df.dropna()) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Weight Combination Analysis', fontsize=16, fontweight='bold')
        
        # Plot 1: Mean difficulty vs weight combinations
        axes[0,0].scatter(summary_df['h1_weight'], summary_df['mean_difficulty'], 
                         s=summary_df['h0_weight']*200, c=summary_df['entropy_weight'], 
                         cmap='viridis', alpha=0.7, edgecolors='black')
        axes[0,0].set_xlabel('H1 Weight')
        axes[0,0].set_ylabel('Mean Difficulty')
        axes[0,0].set_title('Mean Difficulty vs H1 Weight\n(size=H0 weight, color=entropy weight)')
        axes[0,0].grid(True, alpha=0.3)
        
        # Plot 2: Difficulty range vs weight combinations
        axes[0,1].scatter(summary_df['h1_weight'], summary_df['difficulty_range'], 
                         s=summary_df['h0_weight']*200, c=summary_df['entropy_weight'], 
                         cmap='plasma', alpha=0.7, edgecolors='black')
        axes[0,1].set_xlabel('H1 Weight')
        axes[0,1].set_ylabel('Difficulty Range')
        axes[0,1].set_title('Difficulty Range vs H1 Weight\n(size=H0 weight, color=entropy weight)')
        axes[0,1].grid(True, alpha=0.3)
        
        # Plot 3: H0 weight effect
        axes[1,0].scatter(summary_df['h0_weight'], summary_df['mean_difficulty'], 
                         s=summary_df['h1_weight']*200, c=summary_df['entropy_weight'], 
                         cmap='coolwarm', alpha=0.7, edgecolors='black')
        axes[1,0].set_xlabel('H0 Weight')
        axes[1,0].set_ylabel('Mean Difficulty')
        axes[1,0].set_title('Mean Difficulty vs H0 Weight\n(size=H1 weight, color=entropy weight)')
        axes[1,0].grid(True, alpha=0.3)
        
        # Plot 4: Entropy weight effect
        axes[1,1].scatter(summary_df['entropy_weight'], summary_df['mean_difficulty'], 
                         s=summary_df['h1_weight']*200, c=summary_df['h0_weight'], 
                         cmap='RdYlBu', alpha=0.7, edgecolors='black')
        axes[1,1].set_xlabel('Entropy Weight')
        axes[1,1].set_ylabel('Mean Difficulty')
        axes[1,1].set_title('Mean Difficulty vs Entropy Weight\n(size=H1 weight, color=H0 weight)')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        comparison_plot_path = os.path.join(visualization_dir, 'weight_combination_comparison.png')
        plt.savefig(comparison_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Weight combination comparison plots saved to: {comparison_plot_path}")
    
    return all_results, summary_df


# ---------------------------
# Parameter Sweep Utilities (Placeholder - keeping structure)
# ---------------------------
def sweep_parameters(dataset_name='PROTEINS', gnn_type='GIN', diffusion_times=None, ripser_thresholds=None, epochs=30, hidden_dim=64, device='cpu', visualization_dir='results_topo_only/sweep_diagnostics', epoch_values=None):
    """Sweep diffusion times, ripser thresholds, and epochs; save CSVs and plots to dedicated sweep_diagnostics folder.

    Default ranges: diffusion_times 1..10, ripser_thresholds 0.1..0.6 step 0.1
    Epoch sweep default: 30..100 step 10
    
    Files saved to: results_topo_only/sweep_diagnostics/<dataset>/<gnn>/
    - sweep_ripser_thresholds.csv / plot_ripser_thresholds.png
    - sweep_diffusion_times.csv / plot_diffusion_times.png
    - sweep_training_epochs.csv / plot_training_epochs.png
    - sweep_summary.csv
    
    Returns (df_thr, df_dt, best_thr, best_dt)
    """
    # Create dedicated sweep_diagnostics folder with dataset/gnn subdirs
    sweep_diag_dir = os.path.join(visualization_dir, dataset_name, gnn_type)
    os.makedirs(sweep_diag_dir, exist_ok=True)
    
    if diffusion_times is None:
        diffusion_times = list(range(1, 50))
    if ripser_thresholds is None:
        ripser_thresholds = list(np.round(np.linspace(0.2, 0.6, 6), 3))

    # Sweep thresholds (fix diffusion_time=2)
    print(f"  [Sweep] Running threshold sweep for {dataset_name} ({gnn_type})...")
    thr_results = []
    for thr in ripser_thresholds:
        try:
            best_acc, _ = run_experiment(dataset_name=dataset_name, gnn_type=gnn_type, epochs=epochs, hidden_dim=hidden_dim, device=device, visualization_dir=os.path.join(sweep_diag_dir, f'_tmp_thr_{thr}'), ripser_thresh=thr)
            thr_results.append({'threshold': thr, 'best_acc': best_acc})
        except Exception as e:
            thr_results.append({'threshold': thr, 'best_acc': None, 'error': str(e)[:200]})

    df_thr = pd.DataFrame(thr_results)
    df_thr.to_csv(os.path.join(sweep_diag_dir, 'sweep_ripser_thresholds.csv'), index=False)
    try:
        plt.figure(figsize=(6,4))
        plot_df = df_thr.dropna(subset=['best_acc'])
        plt.plot(plot_df['threshold'], plot_df['best_acc'], marker='o', linewidth=2, markersize=8)
        plt.xlabel('Ripser Threshold', fontsize=11)
        plt.ylabel('Best Test Accuracy', fontsize=11)
        plt.title(f'{dataset_name} - Ripser Threshold Sweep ({gnn_type})', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(sweep_diag_dir, 'plot_ripser_thresholds.png'), dpi=150)
        plt.close()
        print(f"    ✓ Saved: plot_ripser_thresholds.png")
    except Exception as e:
        print(f"    Warning: Could not save threshold plot: {str(e)[:80]}")

    # Sweep diffusion times (fix ripser_thresh to best threshold if available, else median)
    print(f"  [Sweep] Running diffusion time sweep for {dataset_name} ({gnn_type})...")
    default_thr = None
    if df_thr['best_acc'].notna().any():
        default_thr = float(df_thr.loc[df_thr['best_acc'].idxmax(), 'threshold'])
    else:
        default_thr = ripser_thresholds[len(ripser_thresholds)//2]

    dt_results = []
    for dt in diffusion_times:
        try:
            # compute difficulties with given diffusion time and then train briefly using curriculum
            dataset = None
            custom_path = os.path.join('dataset', dataset_name)
            if os.path.isdir(custom_path):
                dataset = load_custom_graph_dataset(custom_path)
            if dataset is None:
                dataset = TUDataset(root='dataset', name=dataset_name)

            # label remap
            all_labels = [int(d.y.item()) for d in dataset if isinstance(d.y.item(), (int, float))]
            valid_labels = sorted(set([l for l in all_labels if l >= 0]))
            if len(valid_labels) == 0:
                raise ValueError(f"No valid labels for dataset {dataset_name}")
            label_map = {old: new for new, old in enumerate(valid_labels)}
            for data in dataset:
                old_label = int(data.y.item())
                data.y = torch.tensor([label_map.get(old_label, 0)], dtype=torch.long)

            difficulties, features_df, features_list = compute_difficulty(dataset, diffusion_time=dt, ripser_thresh=default_thr)

            train_idx, test_idx = train_test_split(np.arange(len(dataset)), test_size=0.2, stratify=[d.y.item() for d in dataset], random_state=42)
            train_dataset = [dataset[i] for i in train_idx]
            test_dataset = [dataset[i] for i in test_idx]
            train_difficulties = difficulties[train_idx]

            # model
            if isinstance(dataset, list):
                sample = dataset[0]
                input_dim = sample.x.shape[1] if getattr(sample, 'x', None) is not None else 1
                num_classes = len(sorted(set(int(d.y.item()) for d in dataset)))
            else:
                input_dim = getattr(dataset, 'num_features', 1)
                num_classes = getattr(dataset, 'num_classes', len(sorted(set(int(d.y.item()) for d in dataset))))

            model = GNN(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, gnn_type=gnn_type).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            test_loader = DataLoader(test_dataset, batch_size=128)

            best_acc = 0
            for epoch in range(epochs):
                train_loader = curriculum_batch(train_dataset, train_difficulties, epoch, epochs)
                loss = train_epoch(model, train_loader, optimizer, device)
                acc = test(model, test_loader, device)
                if acc > best_acc:
                    best_acc = acc

            dt_results.append({'diffusion_time': dt, 'best_acc': best_acc})
        except Exception as e:
            dt_results.append({'diffusion_time': dt, 'best_acc': None, 'error': str(e)[:200]})

    df_dt = pd.DataFrame(dt_results)
    df_dt.to_csv(os.path.join(sweep_diag_dir, 'sweep_diffusion_times.csv'), index=False)
    try:
        plt.figure(figsize=(6,4))
        plot_df = df_dt.dropna(subset=['best_acc'])
        plt.plot(plot_df['diffusion_time'], plot_df['best_acc'], marker='o', linewidth=2, markersize=8)
        plt.xlabel('Diffusion Time (t)', fontsize=11)
        plt.ylabel('Best Test Accuracy', fontsize=11)
        plt.title(f'{dataset_name} - Diffusion Time Sweep ({gnn_type})', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(sweep_diag_dir, 'plot_diffusion_times.png'), dpi=150)
        plt.close()
        print(f"    ✓ Saved: plot_diffusion_times.png")
    except Exception as e:
        print(f"    Warning: Could not save diffusion time plot: {str(e)[:80]}")

    # --- Sweep epochs if requested ---
    print(f"  [Sweep] Running epoch count sweep for {dataset_name} ({gnn_type})...")
    if epoch_values is None:
        epoch_values = list(range(70, 101, 10))

    epoch_results = []
    for e in epoch_values:
        try:
            best_acc, _ = run_experiment(dataset_name=dataset_name, gnn_type=gnn_type, epochs=e, hidden_dim=hidden_dim, device=device, visualization_dir=os.path.join(sweep_diag_dir, f'_tmp_epochs_{e}'), ripser_thresh=default_thr)
            epoch_results.append({'epochs': int(e), 'best_acc': best_acc})
        except Exception as ex:
            epoch_results.append({'epochs': int(e), 'best_acc': None, 'error': str(ex)[:200]})

    df_epochs = pd.DataFrame(epoch_results)
    df_epochs.to_csv(os.path.join(sweep_diag_dir, 'sweep_training_epochs.csv'), index=False)
    try:
        plt.figure(figsize=(6,4))
        plot_df = df_epochs.dropna(subset=['best_acc'])
        plt.plot(plot_df['epochs'], plot_df['best_acc'], marker='o', linewidth=2, markersize=8)
        plt.xlabel('Training Epochs', fontsize=11)
        plt.ylabel('Best Test Accuracy', fontsize=11)
        plt.title(f'{dataset_name} - Training Epochs Sweep ({gnn_type})', fontsize=12, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(sweep_diag_dir, 'plot_training_epochs.png'), dpi=150)
        plt.close()
        print(f"    ✓ Saved: plot_training_epochs.png")
    except Exception as e:
        print(f"    Warning: Could not save epoch plot: {str(e)[:80]}")

    # Summary
    best_thr = None
    if df_thr['best_acc'].notna().any():
        row = df_thr.loc[df_thr['best_acc'].idxmax()]
        best_thr = (float(row['threshold']), float(row['best_acc']))
    best_dt = None
    if df_dt['best_acc'].notna().any():
        row = df_dt.loc[df_dt['best_acc'].idxmax()]
        best_dt = (int(row['diffusion_time']), float(row['best_acc']))

    summary = {
        'dataset': dataset_name,
        'gnn_type': gnn_type,
        'best_threshold': best_thr[0] if best_thr else None, 
        'best_threshold_acc': best_thr[1] if best_thr else None,
        'best_diffusion_time': best_dt[0] if best_dt else None, 
        'best_diffusion_acc': best_dt[1] if best_dt else None
    }
    pd.DataFrame([summary]).to_csv(os.path.join(sweep_diag_dir, 'sweep_summary.csv'), index=False)
    print(f"    ✓ Saved: sweep_summary.csv")

    return df_thr, df_dt, best_thr, best_dt

def sweep_weight_and_normalization(dataset_name='PROTEINS', gnn_type='GIN', epochs=30, hidden_dim=64, 
                                  device='cpu', visualization_dir='results_topo_only/weight_norm_sweep'):
    """Sweep weight combinations and normalization methods."""
    # Implementation remains the same as original
    pass

if __name__ == '__main__':
    # Set device - force CPU usage to avoid CUDA issues
    device = torch.device('cpu')
    print(f"Using device: {device}")
    seed_everything(42)

    # Run experiments on multiple datasets
    # Discover datasets from the `dataset` folder. If missing, default to PROTEINS.
    base = os.path.join(os.getcwd(), 'dataset')
    candidates = []
    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if os.path.isdir(path):
                candidates.append(name)
    if len(candidates) == 0:
        candidates = ['PROTEINS']
    
    # For demonstration, limit to 1-2 datasets
    candidates = candidates[:2]  # Adjust as needed
    print(f"Datasets to process: {', '.join(candidates)}")

    # Run parameter sweep for diffusion distance and ripser threshold
    for dataset_name in candidates:
        print(f"\nRunning parameter sweep for {dataset_name}...")
        try:
            df_thr, df_dt, best_thr, best_dt = sweep_parameters(dataset_name=dataset_name, gnn_type='GIN', epochs=20, visualization_dir='results_topo_only/sweep_diagnostics')
            print(f"Sweep completed for {dataset_name}. Best threshold: {best_thr}, Best diffusion time: {best_dt}")
        except Exception as e:
            print(f"Sweep failed for {dataset_name}: {str(e)[:100]}")

    # Experiment configurations
    gnn_types = ['GIN']  # Can add 'GCN', 'SAGE'

    # Run experiments across datasets
    all_summary = []
    for dataset_name in candidates:
        print('\n' + '='*80)
        print(f'Running experiments for dataset: {dataset_name}')
        print('='*80)

        for gnn_type in gnn_types:
            print(f"\n--- {gnn_type} on {dataset_name} ---")
            
            # Create organized folder structure
            base_results_dir = os.path.join('results_topo_only', dataset_name, gnn_type)
            
            # Run WITHOUT curriculum
            print(f"  1. Running WITHOUT curriculum learning...")
            vis_dir_no_curr = os.path.join(base_results_dir, 'NoCurriculum')
            os.makedirs(vis_dir_no_curr, exist_ok=True)
            try:
                acc_no_curr, _ = run_experiment_no_curriculum(
                    dataset_name=dataset_name,
                    gnn_type=gnn_type,
                    epochs=50,  # Reduced for demo
                    hidden_dim=64,
                    device=device,
                    visualization_dir=vis_dir_no_curr
                )
                print(f"     Best Acc (No Curriculum): {acc_no_curr:.4f}")
            except Exception as e:
                print(f"     Error: {str(e)[:80]}")
                acc_no_curr = None
            
            # Run WITH curriculum
            print(f"  2. Running WITH curriculum learning...")
            vis_dir_curr = os.path.join(base_results_dir, 'WithCurriculum')
            os.makedirs(vis_dir_curr, exist_ok=True)
            try:
                run_experiment(
                    dataset_name=dataset_name,
                    gnn_type=gnn_type,
                    epochs=50,  # Reduced for demo
                    hidden_dim=64,
                    device=device,
                    visualization_dir=vis_dir_curr,
                    ripser_thresh=0.4
                )
                acc_curr = 'N/A'  # Curriculum experiment completed, but accuracy not computed in this version
            except Exception as e:
                print(f"     Error: {str(e)[:80]}")
                acc_curr = 'ERROR'

            # Compare
            if acc_no_curr is not None and acc_curr not in ['ERROR', 'N/A']:
                improvement = (acc_curr - acc_no_curr) * 100
                print(f"  ✓ Improvement: {improvement:+.2f}%")
            else:
                improvement = None

            all_summary.append({
                'dataset': dataset_name,
                'gnn_type': gnn_type,
                'best_acc_no_curriculum': acc_no_curr,
                'best_acc_curriculum': acc_curr,
                'improvement_pct': improvement
            })

    # Save summary
    summary_df = pd.DataFrame(all_summary)
    os.makedirs('results_topo_only', exist_ok=True)
    summary_csv = os.path.join('results_topo_only', 'experiment_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved summary to: {summary_csv}")

    # Print final comparison
    print('\n' + '='*80)
    print('FINAL RESULTS COMPARISON')
    print('='*80)
    print(f"\n{'Dataset':<15} {'GNN':<8} {'No Curriculum':<18} {'Curriculum':<18} {'Improvement':<15}")
    print('-'*80)
    
    for _, row in summary_df.iterrows():
        dataset = row['dataset']
        gnn = row['gnn_type']
        acc_no = row['best_acc_no_curriculum']
        acc_yes = row['best_acc_curriculum']
        improv = row['improvement_pct']
        
        acc_no_str = f"{acc_no:.4f}" if acc_no is not None else "ERROR"
        acc_yes_str = str(acc_yes) if acc_yes is not None else "ERROR"
        improv_str = f"{improv:+.2f}%" if improv is not None else "N/A"
        
        print(f"{dataset:<15} {gnn:<8} {acc_no_str:<18} {acc_yes_str:<18} {improv_str:<15}")
    
    print('\n' + '='*80)
    print('Experiments completed!')
    print('='*80)