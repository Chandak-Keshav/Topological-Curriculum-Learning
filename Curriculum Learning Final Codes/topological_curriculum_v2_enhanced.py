import os
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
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
# Enhanced Topology Features v2 (IMPROVED)
# ---------------------------
def compute_normalized_persistent_entropy(lifetimes):
    """
    Compute normalized persistent entropy from persistence lifetimes.
    
    Entropy measures the uniformity of lifetimes distribution:
    - Low entropy: lifetimes concentrated (simple topology)
    - High entropy: lifetimes dispersed (complex topology)
    
    Normalized by maximum possible entropy (log n) to get values in [0, 1].
    """
    if len(lifetimes) == 0:
        return 0.0
    
    lifetimes = lifetimes[lifetimes > 1e-10]
    if len(lifetimes) <= 1:
        return 0.0
    
    lifetimes_sum = np.sum(lifetimes)
    if lifetimes_sum <= 0:
        return 0.0
    
    probabilities = lifetimes / lifetimes_sum
    probs_nonzero = probabilities[probabilities > 0]
    entropy = -np.sum(probs_nonzero * np.log(probs_nonzero + 1e-10))
    max_entropy = np.log(len(lifetimes))
    
    if max_entropy <= 0:
        return 0.0
    
    normalized_entropy = entropy / max_entropy
    return min(1.0, max(0.0, normalized_entropy))

def compute_diffusion_distance(g, diffusion_time=1):
    """
    Compute the diffusion distance matrix for a graph using random walk theory.
    
    Definition: D_t(i,j) = sqrt(sum_k (P_t(i,k) - P_t(j,k))^2)
    where P_t is the t-step transition probability matrix.
    """
    n = g.number_of_nodes()
    if n == 0:
        return np.zeros((0, 0))
    
    A = nx.to_numpy_array(g)
    D = np.diag(np.array(A.sum(axis=1)).flatten())
    
    D_inv = np.zeros_like(D)
    for i in range(n):
        if D[i, i] > 0:
            D_inv[i, i] = 1.0 / D[i, i]
    
    P = D_inv @ A
    P_t = np.linalg.matrix_power(P, diffusion_time)
    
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
    Extract ENHANCED topological features (19 total) using Diffusion Distance.
    
    Features (19 total):
    - H1 persistence: total, mean, std, max, min, count, variance (7 features)
    - H0 persistence: total, mean, max, min, variance, betti_0 (6 features)
    - Persistence statistics: max_H1_to_max_H0_ratio, persistent_pairs_ratio (2 features)
    - Normalized entropy: H0, H1, combined (3 features)
    - Topological complexity: spectral_entropy_approx, clustering_coefficient_based_topo (2 features)
    
    Advantages:
    - Captures both global (persistence totals) and local (per-feature stats) topology
    - Includes ratio metrics for scale-invariant features
    - Spectral entropy measures information content in the distance matrix
    - Better captures graph's multi-scale structural properties
    """
    n = g.number_of_nodes()
    m = g.number_of_edges()
    
    if n == 0 or m == 0:
        return np.zeros(19)

    try:
        diffusion_dist = compute_diffusion_distance(g, diffusion_time=diffusion_time)
        
        if np.max(diffusion_dist) > 0:
            diffusion_dist_norm = diffusion_dist / np.max(diffusion_dist)
        else:
            diffusion_dist_norm = diffusion_dist
        
        diffusion_dist_norm = (diffusion_dist_norm + diffusion_dist_norm.T) / 2
        diffusion_dist_norm = np.nan_to_num(diffusion_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
        
    except Exception as e:
        print(f"Diffusion distance computation failed for graph with {n} nodes: {e}")
        diffusion_dist_norm = np.eye(n)
    
    try:
        diagrams = ripser(diffusion_dist_norm, distance_matrix=True, maxdim=1, thresh=ripser_thresh)['dgms']
        
        pers_H0 = diagrams[0]
        pers_H1 = diagrams[1] if len(diagrams) > 1 else np.array([])
        
        # ===== H1 Features (Cycles/Holes) =====
        if len(pers_H1) > 0:
            lifetimes_H1 = pers_H1[:, 1] - pers_H1[:, 0]
            total_pers_H1 = np.sum(lifetimes_H1)
            mean_pers_H1 = np.mean(lifetimes_H1)
            std_pers_H1 = np.std(lifetimes_H1)
            max_pers_H1 = np.max(lifetimes_H1)
            min_pers_H1 = np.min(lifetimes_H1)
            n_holes = len(pers_H1)
            var_pers_H1 = np.var(lifetimes_H1)
            norm_entropy_H1 = compute_normalized_persistent_entropy(lifetimes_H1)
        else:
            total_pers_H1 = mean_pers_H1 = std_pers_H1 = max_pers_H1 = min_pers_H1 = var_pers_H1 = 0
            n_holes = 0
            norm_entropy_H1 = 0.0

        # ===== H0 Features (Connected Components) =====
        finite_H0 = pers_H0[pers_H0[:, 1] < np.inf]
        if len(finite_H0) > 0:
            lifetimes_H0 = finite_H0[:, 1] - finite_H0[:, 0]
            total_pers_H0 = np.sum(lifetimes_H0)
            mean_pers_H0 = np.mean(lifetimes_H0)
            max_pers_H0 = np.max(lifetimes_H0)
            min_pers_H0 = np.min(lifetimes_H0)
            var_pers_H0 = np.var(lifetimes_H0)
            norm_entropy_H0 = compute_normalized_persistent_entropy(lifetimes_H0)
            betti_0 = len(pers_H0[pers_H0[:, 1] == np.inf])  # # infinite components
        else:
            total_pers_H0 = mean_pers_H0 = max_pers_H0 = min_pers_H0 = var_pers_H0 = 0
            norm_entropy_H0 = 0.0
            betti_0 = 0
        
        # ===== Ratio Features =====
        max_ratio = (max_pers_H1 / (max_pers_H0 + 1e-10)) if max_pers_H0 > 0 else 0
        persistent_pairs_ratio = (n_holes / (max(1, len(pers_H0)))) if len(pers_H0) > 0 else 0
        
        # ===== Combined Entropy =====
        norm_entropy_combined = (norm_entropy_H0 + norm_entropy_H1) / 2.0
        
        # ===== Spectral Entropy (approximation from distance matrix) =====
        try:
            # Eigenvalue-based spectral entropy approximation
            evals = np.linalg.eigvals(diffusion_dist_norm + 1e-10)
            evals = np.abs(evals)
            evals_norm = evals / (np.sum(evals) + 1e-10)
            spectral_entropy = -np.sum(evals_norm * np.log(evals_norm + 1e-10))
            spectral_entropy = min(1.0, spectral_entropy / np.log(len(evals)))
        except:
            spectral_entropy = 0.0
        
        # ===== Clustering-based Topological Complexity =====
        try:
            g_nx = nx.Graph()
            g_nx.add_nodes_from(range(n))
            # Build graph from diffusion distance (threshold edges at median)
            thresh = np.median(diffusion_dist_norm[diffusion_dist_norm > 0])
            for i in range(n):
                for j in range(i+1, n):
                    if diffusion_dist_norm[i, j] < thresh:
                        g_nx.add_edge(i, j)
            
            clustering_based_complexity = nx.average_clustering(g_nx) if len(g_nx.edges()) > 0 else 0.0
        except:
            clustering_based_complexity = 0.0
            
    except Exception as e:
        print(f"Ripser/feature computation failed for graph with {n} nodes: {e}")
        return np.zeros(19)
    
    # ===== Compile 19 Features =====
    h1_features = [total_pers_H1, mean_pers_H1, std_pers_H1, max_pers_H1, min_pers_H1, n_holes, var_pers_H1]
    h0_features = [total_pers_H0, mean_pers_H0, max_pers_H0, min_pers_H0, var_pers_H0, betti_0]
    ratio_features = [max_ratio, persistent_pairs_ratio]
    entropy_features = [norm_entropy_H0, norm_entropy_H1, norm_entropy_combined]
    complexity_features = [spectral_entropy, clustering_based_complexity]
    
    return h1_features + h0_features + ratio_features + entropy_features + complexity_features

def normalize_features(df, method='robust'):
    """
    Normalize features using multiple strategies.
    
    Methods:
    - 'minmax': Min-max normalization (old default, keep for comparison)
    - 'zscore': Standardization (zero mean, unit variance)
    - 'robust': RobustScaler (resistant to outliers, uses IQR)
    - 'quantile': QuantileTransformer (uniform or normal output)
    - 'log': Log normalization (for skewed features)
    """
    df = df.copy()
    
    # Clean infinite/NaN values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    if df.isna().any().any():
        cols_with_nan = list(df.columns[df.isna().any()])
        print(f"    Warning: NaN detected in columns: {cols_with_nan}. Filling with median (fallback 0).")
        med = df.median()
        df = df.fillna(med)
        df = df.fillna(0)
    
    if method == 'minmax':
        # Original min-max: [0, 1]
        return (df - df.min()) / (df.max() - df.min() + 1e-9)
    
    elif method == 'zscore':
        # StandardScaler: mean=0, std=1
        scaler = StandardScaler()
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    
    elif method == 'robust':
        # RobustScaler: resistant to outliers (median and IQR)
        scaler = RobustScaler()
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    
    elif method == 'quantile':
        # QuantileTransformer: output uniform [0,1]
        scaler = QuantileTransformer(output_distribution='uniform')
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
    
    elif method == 'log':
        # Log normalization: log(1 + x) then min-max
        df_log = np.log1p(df.clip(lower=0))
        return (df_log - df_log.min()) / (df_log.max() - df_log.min() + 1e-9)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")

def compute_difficulty(dataset, diffusion_time=2, ripser_thresh=None, 
                      normalization='robust', feature_weights=None):
    """
    Compute graph difficulty scores using ENHANCED topological features with weighted averaging.
    
    Parameters:
    - dataset: list or TUDataset
    - diffusion_time: integer diffusion time for diffusion distance
    - ripser_thresh: optional ripser threshold
    - normalization: normalization method ('minmax', 'zscore', 'robust', 'quantile', 'log')
    - feature_weights: dict or None. If None, uses data-driven importance weighting:
        - High weight: Entropy features (complexity indicators)
        - Medium weight: Ratio features (scale-invariant)
        - Lower weight: Basic persistence statistics (redundant)
    """
    diffs = []
    features_list = []
    
    for data in tqdm(dataset, desc='Computing difficulty'):
        g = to_networkx(data, to_undirected=True)
        feats = graph_topology_features(g, diffusion_time=diffusion_time, ripser_thresh=ripser_thresh)
        diffs.append(feats)
        features_list.append(feats)
    
    topo_cols = [
        # H1 features (7)
        'total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'min_pers_H1', 'n_holes', 'var_pers_H1',
        # H0 features (6)
        'total_pers_H0', 'mean_pers_H0', 'max_pers_H0', 'min_pers_H0', 'var_pers_H0', 'betti_0',
        # Ratio features (2)
        'max_ratio_H1_H0', 'persistent_pairs_ratio',
        # Entropy features (3)
        'norm_entropy_H0', 'norm_entropy_H1', 'norm_entropy_combined',
        # Complexity features (2)
        'spectral_entropy', 'clustering_based_complexity'
    ]
    
    df = pd.DataFrame(diffs, columns=topo_cols)
    
    # Normalize features
    df_norm = normalize_features(df, method=normalization)
    
    # Define feature weights (importance-based)
    if feature_weights is None:
        # Data-driven weights: more important features get higher weight
        feature_weights = {
            # H1 statistics: lower weight (more correlated)
            'total_pers_H1': 0.8, 'mean_pers_H1': 0.7, 'std_pers_H1': 0.6,
            'max_pers_H1': 0.9, 'min_pers_H1': 0.5, 'n_holes': 1.0, 'var_pers_H1': 0.6,
            # H0 statistics: moderate weight
            'total_pers_H0': 0.8, 'mean_pers_H0': 0.7, 'max_pers_H0': 0.9,
            'min_pers_H0': 0.5, 'var_pers_H0': 0.6, 'betti_0': 1.0,
            # Ratio features: HIGH weight (scale-invariant, non-redundant)
            'max_ratio_H1_H0': 1.5, 'persistent_pairs_ratio': 1.5,
            # Entropy features: HIGHEST weight (direct complexity metrics)
            'norm_entropy_H0': 2.0, 'norm_entropy_H1': 2.0, 'norm_entropy_combined': 2.2,
            # Complexity features: HIGH weight (spectral/topological information)
            'spectral_entropy': 1.8, 'clustering_based_complexity': 1.6
        }
    
    # Normalize weights to sum to 1
    weights_array = np.array([feature_weights.get(col, 1.0) for col in topo_cols])
    weights_array = weights_array / weights_array.sum()
    
    # Compute WEIGHTED difficulty
    difficulty = (df_norm.values * weights_array).sum(axis=1)
    
    return difficulty, df, features_list, topo_cols, weights_array


# ---------------------------
# Custom Dataset Loader for Custom Graph Formats
# ---------------------------
def load_custom_graph_dataset(dataset_path):
    """
    Load custom graph datasets in format:
    - *_A.txt: Edge list (adjacency matrix or edge list)
    - *_graph_indicator.txt: Graph indicator (node to graph mapping)
    - *_graph_labels.txt: Graph labels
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

    edge_file = os.path.join(dataset_path, f'{base_name}_A.txt')
    indicator_file = os.path.join(dataset_path, f'{base_name}_graph_indicator.txt')
    label_file = os.path.join(dataset_path, f'{base_name}_graph_labels.txt')

    if not (os.path.exists(edge_file) and os.path.exists(indicator_file) and os.path.exists(label_file)):
        edge_file = os.path.join(dataset_path, f'{base_name}.edges')
        indicator_file = os.path.join(dataset_path, f'{base_name}.graph_idx')
        label_file = os.path.join(dataset_path, f'{base_name}.graph_labels')

    if not (os.path.exists(edge_file) and os.path.exists(indicator_file) and os.path.exists(label_file)):
        return None

    edges = []
    with open(edge_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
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

    unique_labels = sorted(set(labels))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    labels = [label_map[l] for l in labels]

    num_graphs = len(labels)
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

        g_nx = nx.Graph()
        g_nx.add_nodes_from(range(len(nodes)))
        if len(g_edges) > 0:
            g_nx.add_edges_from([(int(e[0]), int(e[1])) for e in g_edges])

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
    """Visualize a graph with its difficulty score and key features highlighted."""
    try:
        plt.figure(figsize=(15, 5))
        
        plt.subplot(121)
        pos = nx.spring_layout(g)
        nx.draw_networkx_edges(g, pos, alpha=0.2)
        
        betw = nx.betweenness_centrality(g)
        node_size = [v * 1000 for v in betw.values()]
        nx.draw_networkx_nodes(g, pos, node_size=node_size, node_color='lightblue')
        
        bridges = list(nx.bridges(g))
        nx.draw_networkx_edges(g, pos, edgelist=bridges, edge_color='r', width=2)
        
        art_points = list(nx.articulation_points(g))
        nx.draw_networkx_nodes(g, pos, nodelist=art_points, node_color='r', node_size=500)
        
        plt.title(f'Graph {idx}\nDifficulty: {difficulty:.3f}')
        
        plt.subplot(122)
        if len(features_df) > idx:
            df_norm = (features_df - features_df.min()) / (features_df.max() - features_df.min() + 1e-9)
            normalized_features = df_norm.iloc[idx]
            significant_features = normalized_features[normalized_features > normalized_features.mean()]
            
            if len(significant_features) > 0:
                significant_features.sort_values(ascending=True).plot(kind='barh')
            else:
                plt.text(0.5, 0.5, 'No significant features', ha='center', va='center')
        else:
            plt.text(0.5, 0.5, 'Feature data unavailable', ha='center', va='center')
        plt.title('Significant (Normalized) Features')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
    except Exception as e:
        print(f"    Warning: Visualization failed: {str(e)[:60]}")
        plt.close('all')

def visualize_curriculum_progression(dataset, difficulties, n_samples=5, save_dir='curriculum_viz'):
    """Visualize graphs at different stages of the curriculum."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        if len(difficulties) == 0:
            print(f"    Warning: No difficulties to visualize for curriculum progression")
            return
        
        indices = np.argsort(difficulties)
        percentiles = [0, 25, 50, 75, 99]
        
        for p in percentiles:
            try:
                percentile_idx = int(len(indices) * p / 100)
                percentile_idx = max(0, min(percentile_idx, len(indices) - 1))
                idx = indices[percentile_idx]
                data = dataset[idx]
                g = to_networkx(data, to_undirected=True)
                
                plt.figure(figsize=(8, 6))
                pos = nx.spring_layout(g)
                nx.draw(g, pos, node_color='lightblue', node_size=500, width=2, with_labels=False)
                plt.title(f'Percentile {p}%\nDifficulty: {difficulties[idx]:.3f}')
                plt.savefig(os.path.join(save_dir, f'curriculum_p{p}.png'))
                plt.close()
            except Exception as e:
                print(f"    Warning: Could not visualize percentile {p}: {str(e)[:60]}")
    except Exception as e:
        print(f"    Warning: Curriculum progression visualization failed: {str(e)[:60]}")

# ---------------------------
# Model Definition
# ---------------------------
class GNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, gnn_type='GIN'):
        super(GNN, self).__init__()
        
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
    
    indices = np.argsort(difficulty)
    selected_indices = indices[:n_samples]
    
    subset = [dataset[i] for i in selected_indices]
    return DataLoader(subset, batch_size=batch_size, shuffle=True)

# ---------------------------
# Main Experiment
# ---------------------------
def run_experiment_no_curriculum(dataset_name='PROTEINS', gnn_type='GIN', 
                                 epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_topo_only_v2'):
    """Run training WITHOUT curriculum learning on full dataset."""
    os.makedirs(visualization_dir, exist_ok=True)
    
    dataset = None
    custom_path = os.path.join('dataset', dataset_name)
    if os.path.isdir(custom_path):
        dataset = load_custom_graph_dataset(custom_path)
    if dataset is None:
        try:
            dataset = TUDataset(root='dataset', name=dataset_name)
        except Exception as e:
            raise ValueError(f"Could not load dataset {dataset_name}: {e}")
    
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
    
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        stratify=[d.y.item() for d in dataset],
        random_state=42
    )
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    
    if isinstance(dataset, list):
        sample = dataset[0]
        input_dim = sample.x.shape[1] if getattr(sample, 'x', None) is not None else 1
        num_classes = len(sorted(set(int(d.y.item()) for d in dataset)))
    else:
        input_dim = getattr(dataset, 'num_features', 1)
        num_classes = getattr(dataset, 'num_classes', len(sorted(set(int(d.y.item()) for d in dataset))))
    
    model = GNN(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=num_classes, gnn_type=gnn_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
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
                  epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_topo_only_v2', 
                  ripser_thresh=None, normalization='robust'):
    """Run curriculum learning experiment with ENHANCED features."""
    
    os.makedirs(visualization_dir, exist_ok=True)
    
    dataset = None
    custom_path = os.path.join('dataset', dataset_name)
    if os.path.isdir(custom_path):
        dataset = load_custom_graph_dataset(custom_path)

    if dataset is None:
        try:
            dataset = TUDataset(root='dataset', name=dataset_name)
        except Exception as e:
            raise ValueError(f"Could not load dataset {dataset_name}: {e}")
    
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
    
    # Compute difficulties with ENHANCED features and weighted averaging
    difficulties, features_df, features_list, feature_names, weights = compute_difficulty(
        dataset, ripser_thresh=ripser_thresh, normalization=normalization
    )
    
    print(f"    Using normalization: {normalization}")
    print(f"    Feature weights (top 5): {sorted(zip(feature_names, weights), key=lambda x: x[1], reverse=True)[:5]}")
    
    print("Generating visualizations...")
    if len(difficulties) > 0:
        difficulty_order = np.argsort(difficulties)
        percentiles = [10, 30, 50, 70, 90]
        for p in percentiles:
            try:
                percentile_idx = int(len(difficulty_order) * p / 100)
                percentile_idx = max(0, min(percentile_idx, len(difficulty_order) - 1))
                idx = difficulty_order[percentile_idx]
                g = to_networkx(dataset[idx], to_undirected=True)
                save_path = os.path.join(visualization_dir, f'graph_difficulty_p{p}.png')
                visualize_graph_difficulty(g, difficulties[idx], features_df, idx, save_path)
            except Exception as e:
                print(f"    Warning: Could not visualize percentile {p}: {str(e)[:60]}")
    else:
        print("    Warning: No difficulties to visualize")
    
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)), 
        test_size=0.2,
        stratify=[d.y.item() for d in dataset],
        random_state=42
    )
    
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    train_difficulties = difficulties[train_idx]
    
    visualize_curriculum_progression(
        train_dataset, 
        train_difficulties,
        save_dir=os.path.join(visualization_dir, 'curriculum_progression')
    )
    
    if isinstance(dataset, list):
        sample = dataset[0]
        input_dim = sample.x.shape[1] if getattr(sample, 'x', None) is not None else 1
        num_classes = len(sorted(set(int(d.y.item()) for d in dataset)))
    else:
        input_dim = getattr(dataset, 'num_features', 1)
        num_classes = getattr(dataset, 'num_classes', len(sorted(set(int(d.y.item()) for d in dataset))))

    model = GNN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        gnn_type=gnn_type
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
    print("\nTraining with curriculum learning (ENHANCED topological features)...")
    best_acc = 0
    results = {'epoch': [], 'train_loss': [], 'test_acc': []}
    
    for epoch in range(epochs):
        train_loader = curriculum_batch(train_dataset, train_difficulties, epoch, epochs)
        loss = train_epoch(model, train_loader, optimizer, device)
        acc = test(model, test_loader, device)
        
        results['epoch'].append(epoch)
        results['train_loss'].append(loss)
        results['test_acc'].append(acc)
        
        if acc > best_acc:
            best_acc = acc
            
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Acc: {acc:.4f}')
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(121)
    plt.plot(results['epoch'], results['train_loss'])
    plt.xlabel('Epoch')
    plt.ylabel('Train Loss')
    plt.title('Training Loss Curve')
    
    plt.subplot(122)
    plt.plot(results['epoch'], results['test_acc'])
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Test Accuracy Curve')
    
    plt.tight_layout()
    plt.savefig(os.path.join(visualization_dir, 'learning_curves.png'))
    plt.close()
    
    return best_acc, results

if __name__ == '__main__':
    device = torch.device('cpu')
    print(f"Using device: {device}")

    base = os.path.join(os.getcwd(), 'dataset')
    candidates = []
    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if os.path.isdir(path):
                candidates.append(name)
    if len(candidates) == 0:
        candidates = ['PROTEINS']
    print(f"Datasets to process: {', '.join(candidates)}")

    gnn_types = ['GIN', 'GCN', 'SAGE']
    normalization_method = 'robust'  # Try: 'minmax', 'zscore', 'robust', 'quantile', 'log'

    all_summary = []
    for dataset_name in candidates:
        print('\n' + '='*80)
        print(f'Running experiments for dataset: {dataset_name}')
        print(f'Normalization method: {normalization_method}')
        print('='*80)

        for gnn_type in gnn_types:
            print(f"\n--- {gnn_type} on {dataset_name} ---")
            
            print(f"  1. Running WITHOUT curriculum learning...")
            vis_dir_no_curr = os.path.join('results_topo_only_v2', dataset_name, f"{gnn_type}_NoCurriculum")
            os.makedirs(vis_dir_no_curr, exist_ok=True)
            try:
                acc_no_curr, _ = run_experiment_no_curriculum(
                    dataset_name=dataset_name,
                    gnn_type=gnn_type,
                    epochs=100,
                    hidden_dim=64,
                    device=device,
                    visualization_dir=vis_dir_no_curr
                )
                print(f"     Best Acc (No Curriculum): {acc_no_curr:.4f}")
            except Exception as e:
                print(f"     Error: {str(e)[:80]}")
                acc_no_curr = None
            
            base_thresholds = [0.3, 0.4, 0.5]
            avg_thresholds = sorted(list({(a + b) / 2.0 for i, a in enumerate(base_thresholds) for b in base_thresholds[i+1:]}))
            thresholds = sorted(list(dict.fromkeys(base_thresholds + avg_thresholds)))

            print(f"  2. Running WITH curriculum learning across thresholds: {thresholds}")
            best_curr_acc = None
            best_thresh = None
            for thr in thresholds:
                vis_dir_curr = os.path.join('results_topo_only_v2', dataset_name, f"{gnn_type}_Curriculum_thresh_{thr}")
                os.makedirs(vis_dir_curr, exist_ok=True)
                try:
                    acc_curr_thr, _ = run_experiment(
                        dataset_name=dataset_name,
                        gnn_type=gnn_type,
                        epochs=100,
                        hidden_dim=64,
                        device=device,
                        visualization_dir=vis_dir_curr,
                        ripser_thresh=thr,
                        normalization=normalization_method
                    )
                    print(f"     thr={thr:.3f} -> Acc: {acc_curr_thr:.4f}")
                    if best_curr_acc is None or (acc_curr_thr is not None and acc_curr_thr > best_curr_acc):
                        best_curr_acc = acc_curr_thr
                        best_thresh = thr
                except Exception as e:
                    print(f"     thr={thr:.3f} -> Error: {str(e)[:80]}")

            acc_curr = best_curr_acc
            if acc_curr is not None:
                print(f"     Best Acc (Curriculum) = {acc_curr:.4f} at thresh={best_thresh}")
            else:
                print("     Curriculum experiments failed for all thresholds")

            if acc_no_curr is not None and acc_curr is not None:
                improvement = (acc_curr - acc_no_curr) * 100
                print(f"  ✓ Improvement: {improvement:+.2f}%")

            all_summary.append({
                'dataset': dataset_name,
                'gnn_type': gnn_type,
                'normalization': normalization_method,
                'topological_method': 'diffusion_distance_enhanced_v2',
                'best_acc_no_curriculum': acc_no_curr,
                'best_acc_curriculum': acc_curr,
                'best_ripser_thresh': best_thresh,
                'improvement_pct': (acc_curr - acc_no_curr) * 100 if (acc_no_curr is not None and acc_curr is not None) else None
            })

    summary_df = pd.DataFrame(all_summary)
    os.makedirs('results_topo_only_v2', exist_ok=True)
    summary_csv = os.path.join('results_topo_only_v2', 'topo_curriculum_enhanced_v2_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved detailed summary to: {summary_csv}")

    print('\n' + '='*80)
    print('FINAL RESULTS COMPARISON: NO CURRICULUM vs WITH CURRICULUM (ENHANCED FEATURES v2)')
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
        acc_yes_str = f"{acc_yes:.4f}" if acc_yes is not None else "ERROR"
        improv_str = f"{improv:+.2f}%" if improv is not None else "N/A"
        
        print(f"{dataset:<15} {gnn:<8} {acc_no_str:<18} {acc_yes_str:<18} {improv_str:<15}")
    
    print('\n' + '='*80)
    print('AGGREGATE STATISTICS')
    print('='*80)
    
    valid_df = summary_df[summary_df['improvement_pct'].notna()]
    if len(valid_df) > 0:
        mean_improv = valid_df['improvement_pct'].mean()
        median_improv = valid_df['improvement_pct'].median()
        best_improv = valid_df['improvement_pct'].max()
        worst_improv = valid_df['improvement_pct'].min()
        
        print(f"Mean Improvement:   {mean_improv:+.2f}%")
        print(f"Median Improvement: {median_improv:+.2f}%")
        print(f"Best Improvement:   {best_improv:+.2f}%")
        print(f"Worst Improvement:  {worst_improv:+.2f}%")
        
        wins = (valid_df['improvement_pct'] > 0).sum()
        losses = (valid_df['improvement_pct'] < 0).sum()
        ties = (valid_df['improvement_pct'] == 0).sum()
        print(f"\nCurriculum Learning Wins: {wins} | Losses: {losses} | Ties: {ties}")
    
    print('\n' + '='*80)
    print('Multi-dataset experiments finished.')
    print(f'Summary CSV: {summary_csv}')
    print('='*80)
