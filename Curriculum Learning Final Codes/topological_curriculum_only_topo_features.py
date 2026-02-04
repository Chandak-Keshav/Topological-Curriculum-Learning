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
    
    # 4. Compute t-step transition probability: P_t = P^t
    P_t = np.linalg.matrix_power(P, diffusion_time)
    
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
    Extract ONLY topological features (Persistence Diagrams) using Diffusion Distance.
    
    Returns 11 topological features: 8 persistence statistics + 3 normalized entropy measures.
    This variant isolates the contribution of topological features to difficulty.
    
    Features:
    - H1 persistence: total, mean, std, max, count (5 features)
    - H0 persistence: total, mean, max (3 features)
    - Normalized entropy: H0, H1, combined (3 features)
    
    The diffusion distance leverages the transition probability distribution matrix P
    derived from a random walk framework. It measures the dissimilarity between nodes
    based on the probability of reaching one node from another over a specific diffusion time.
    
    Advantages:
    - Effective at detecting topology even in presence of high-dimensional noise
    - Adept at capturing multi-scale structural dependencies based on flow dynamics
    - Robust to noise and represents cleaner signal of graph's fundamental structure
    - Spectral distance embedded in global cost of traversal/flow
    """
    n = g.number_of_nodes()
    m = g.number_of_edges()
    
    # Check for empty graph
    if n == 0 or m == 0:
        return np.zeros(11) # Return a zero vector for 11 topological features if the graph is empty

    # 1. --- Compute Diffusion Distance Matrix for Ripsér ---
    
    try:
        # Compute diffusion distance with provided diffusion_time
        diffusion_dist = compute_diffusion_distance(g, diffusion_time=diffusion_time)
        
        # Normalize distances to [0, 1] for better numerical stability
        if np.max(diffusion_dist) > 0:
            diffusion_dist_norm = diffusion_dist / np.max(diffusion_dist)
        else:
            diffusion_dist_norm = diffusion_dist
        
        # Ensure symmetry and finite values
        diffusion_dist_norm = (diffusion_dist_norm + diffusion_dist_norm.T) / 2
        diffusion_dist_norm = np.nan_to_num(diffusion_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
        
    except Exception as e:
        print(f"Diffusion distance computation failed for graph with {n} nodes: {e}")
        diffusion_dist_norm = np.eye(n)
    
    # 2. --- Persistence Calculation on Diffusion Distance ---
    
    try:
        # ripser with distance_matrix=True to use pre-computed distance matrix
        diagrams = ripser(diffusion_dist_norm, distance_matrix=True, maxdim=1, thresh=ripser_thresh)['dgms']
        
        pers_H0 = diagrams[0]
        pers_H1 = diagrams[1] if len(diagrams) > 1 else np.array([])
        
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
            
    except Exception as e:
        # Fallback if ripser fails
        print(f"Ripsér failed for graph with {n} nodes: {e}")
        total_persistence_H1 = mean_persistence_H1 = persistence_std_H1 = max_persistence_H1 = n_holes = 0
        normalized_entropy_H1 = 0.0
        total_persistence_H0 = mean_persistence_H0 = max_persistence_H0 = 0
        normalized_entropy_H0 = 0.0
        normalized_entropy_combined = 0.0
    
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

    # Normalize features using specified method
    df_norm = normalize_features(df, method=normalization)
    
    # Compute difficulty as weighted average of feature groups
    # H1 features: indices 0-4 (5 features)
    # H0 features: indices 5-7 (3 features)
    # Entropy features: indices 8-10 (3 features)
    h1_features = df_norm.iloc[:, :5]  # total, mean, std, max, n_holes
    h0_features = df_norm.iloc[:, 5:8]  # total, mean, max
    entropy_features = df_norm.iloc[:, 8:]  # 3 entropy measures
    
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
    """Visualize a graph with its difficulty score and key features highlighted."""
    try:
        plt.figure(figsize=(15, 5))
        
        # Graph visualization
        plt.subplot(121)
        pos = nx.spring_layout(g)
        
        # Draw basic graph
        nx.draw_networkx_edges(g, pos, alpha=0.2)
        
        # Highlight high betweenness nodes
        betw = nx.betweenness_centrality(g)
        node_size = [v * 1000 for v in betw.values()]
        nx.draw_networkx_nodes(g, pos, node_size=node_size, node_color='lightblue')
        
        # Highlight bridges
        bridges = list(nx.bridges(g))
        nx.draw_networkx_edges(g, pos, edgelist=bridges, edge_color='r', width=2)
        
        # Highlight articulation points
        art_points = list(nx.articulation_points(g))
        nx.draw_networkx_nodes(g, pos, nodelist=art_points, node_color='r', node_size=500)
        
        plt.title(f'Graph {idx}\nDifficulty: {difficulty:.3f}')
        
        # Feature importance plot
        plt.subplot(122)
        if len(features_df) > idx:
            features = features_df.iloc[idx]
            # Use only normalized features for plotting importance
            df_norm = (features_df - features_df.min()) / (features_df.max() - features_df.min() + 1e-9)
            normalized_features = df_norm.iloc[idx]

            # Select features that are above average normalized score for this graph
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
        
        # Sort by difficulty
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
                nx.draw(g, pos, node_color='lightblue', 
                       node_size=500, width=2, with_labels=False)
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
                                 epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_topo_onlyy'):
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
                  epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_topo_onlyy', ripser_thresh=None, normalization='minmax', h1_weight=0.33, h0_weight=0.33, entropy_weight=0.34):
    """Run curriculum learning experiment with visualization using only topological features."""
    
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
    
    # Compute difficulties with ONLY topological features
    difficulties, features_df, features_list = compute_difficulty(dataset, ripser_thresh=ripser_thresh, normalization=normalization, h1_weight=h1_weight, h0_weight=h0_weight, entropy_weight=entropy_weight) 
    
    # Visualize some examples
    print("Generating visualizations...")
    if len(difficulties) > 0:
        difficulty_order = np.argsort(difficulties)
        percentiles = [10, 30, 50, 70, 90]
        for p in percentiles:
            try:
                percentile_idx = int(len(difficulty_order) * p / 100)
                # Clamp to valid range
                percentile_idx = max(0, min(percentile_idx, len(difficulty_order) - 1))
                idx = difficulty_order[percentile_idx]
                g = to_networkx(dataset[idx], to_undirected=True)
                save_path = os.path.join(visualization_dir, f'graph_difficulty_p{p}.png')
                visualize_graph_difficulty(g, difficulties[idx], features_df, idx, save_path)
            except Exception as e:
                print(f"    Warning: Could not visualize percentile {p}: {str(e)[:60]}")
    else:
        print("    Warning: No difficulties to visualize")
    
    # Split dataset
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)), 
        test_size=0.2,
        stratify=[d.y.item() for d in dataset],
        random_state=42
    )
    
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    train_difficulties = difficulties[train_idx]
    
    # Visualize curriculum progression
    visualize_curriculum_progression(
        train_dataset, 
        train_difficulties,
        save_dir=os.path.join(visualization_dir, 'curriculum_progression')
    )
    
    # Initialize model: determine input_dim and num_classes for both custom lists and TUDataset
    if isinstance(dataset, list):
        sample = dataset[0]
        input_dim = sample.x.shape[1] if getattr(sample, 'x', None) is not None else 1
        num_classes = len(sorted(set(int(d.y.item()) for d in dataset)))
    else:
        input_dim = getattr(dataset, 'num_features', 1)
        num_classes = getattr(dataset, 'num_classes', len(sorted(set(int(d.y.item()) for d in dataset))))

    # Initialize model
    model = GNN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        gnn_type=gnn_type
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
    # Training with curriculum
    print("\nTraining with curriculum learning (topological features only)...")
    best_acc = 0
    results = {'epoch': [], 'train_loss': [], 'test_acc': []}
    
    for epoch in range(epochs):
        # Create curriculum batch
        train_loader = curriculum_batch(train_dataset, train_difficulties, epoch, epochs)
        
        # Train and evaluate
        loss = train_epoch(model, train_loader, optimizer, device)
        acc = test(model, test_loader, device)
        
        # Track results
        results['epoch'].append(epoch)
        results['train_loss'].append(loss)
        results['test_acc'].append(acc)
        
        if acc > best_acc:
            best_acc = acc
            
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Test Acc: {acc:.4f}')
    
    # Plot learning curves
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


# ---------------------------
# Parameter Sweep Utilities
# ---------------------------
def sweep_parameters(dataset_name='PROTEINS', gnn_type='GIN', diffusion_times=None, ripser_thresholds=None, epochs=30, hidden_dim=64, device='cpu', visualization_dir='results_topo_onlyy/sweep_diagnostics', epoch_values=None):
    """Sweep diffusion times, ripser thresholds, and epochs; save CSVs and plots to dedicated sweep_diagnostics folder.

    Default ranges: diffusion_times 1..10, ripser_thresholds 0.1..0.6 step 0.1
    Epoch sweep default: 30..100 step 10
    
    Files saved to: results_topo_onlyy/sweep_diagnostics/<dataset>/<gnn>/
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

def sweep_weight_and_normalization(dataset_name='PROTEINS', gnn_type='GIN', epochs=30, hidden_dim=64, device='cpu', visualization_dir='results_topo_onlyy/weight_norm_sweep'):
    """Sweep weight combinations (normalized to sum to 1.0) and normalization methods; save results to CSV with best configuration.
    
    Tests combinations of normalized weights:
    - h1_ratio: [0.1, 0.2, 0.4, 0.5]
    - h0_ratio: [0.1, 0.2, 0.4, 0.5]
    - entropy_ratio: derived to ensure h1 + h0 + entropy = 1.0
    - normalization: ['minmax', 'zscore', 'robust', 'quantile']
    
    Total configs: 4 normalizations × (combinations of ratios that sum to 1.0) ≈ 64 configurations
    
    Returns: DataFrame with all results and best configuration
    """
    os.makedirs(visualization_dir, exist_ok=True)
    
    h1_ratios = [0.1, 0.2]
    h0_ratios = [0.1, 0.2]
    normalization_methods = ['zscore', 'robust']
    
    # Generate all valid weight combinations that sum to 1.0
    weight_combinations = []
    for h1_r in h1_ratios:
        for h0_r in h0_ratios:
            entropy_r = 1.0 - h1_r - h0_r
            if entropy_r >= 0.0:  # Only include if entropy ratio is non-negative
                weight_combinations.append((h1_r, h0_r, entropy_r))
    
    results = []
    total_configs = len(normalization_methods) * len(weight_combinations)
    current = 0
    
    print(f"\n{'='*80}")
    print(f"WEIGHT & NORMALIZATION SWEEP: {dataset_name} ({gnn_type})")
    print(f"Testing {total_configs} configurations (weights normalized to sum to 1.0)...")
    print(f"{'='*80}\n")
    
    for norm_method in normalization_methods:
        for h1_w, h0_w, entropy_w in weight_combinations:
            current += 1
            config_str = f"[{current}/{total_configs}] norm={norm_method:8s} H1={h1_w:.1f} H0={h0_w:.1f} Ent={entropy_w:.1f}"
            print(config_str, end=' ... ', flush=True)
            
            try:
                vis_dir = os.path.join(visualization_dir, f"config_{current}")
                best_acc, _ = run_experiment(
                    dataset_name=dataset_name,
                    gnn_type=gnn_type,
                    epochs=epochs,
                    hidden_dim=hidden_dim,
                    device=device,
                    visualization_dir=vis_dir,
                    ripser_thresh=None,
                    normalization=norm_method,
                    h1_weight=h1_w,
                    h0_weight=h0_w,
                    entropy_weight=entropy_w
                )
                results.append({
                    'normalization': norm_method,
                    'h1_weight': h1_w,
                    'h0_weight': h0_w,
                    'entropy_weight': entropy_w,
                    'weight_sum': round(h1_w + h0_w + entropy_w, 10),
                    'test_accuracy': best_acc
                })
                print(f"Acc: {best_acc:.4f}")
            except Exception as e:
                results.append({
                    'normalization': norm_method,
                    'h1_weight': h1_w,
                    'h0_weight': h0_w,
                    'entropy_weight': entropy_w,
                    'weight_sum': round(h1_w + h0_w + entropy_w, 10),
                    'test_accuracy': None,
                    'error': str(e)[:100]
                })
                print(f"ERROR: {str(e)[:50]}")
    
    # Save results
    df_results = pd.DataFrame(results)
    result_csv = os.path.join(visualization_dir, 'weight_norm_sweep_results.csv')
    df_results.to_csv(result_csv, index=False)
    print(f"\nSaved all results to: {result_csv}")
    
    # Find best configuration
    valid_results = df_results[df_results['test_accuracy'].notna()].copy()
    if len(valid_results) == 0:
        print("ERROR: No valid results found!")
        return df_results, None
    
    best_row = valid_results.loc[valid_results['test_accuracy'].idxmax()]
    best_config = {
        'normalization': best_row['normalization'],
        'h1_weight': float(best_row['h1_weight']),
        'h0_weight': float(best_row['h0_weight']),
        'entropy_weight': float(best_row['entropy_weight']),
        'test_accuracy': float(best_row['test_accuracy'])
    }
    
    print(f"\n{'='*80}")
    print(f"BEST CONFIGURATION FOUND:")
    print(f"  Normalization Method: {best_config['normalization']}")
    print(f"  H1 Weight: {best_config['h1_weight']}")
    print(f"  H0 Weight: {best_config['h0_weight']}")
    print(f"  Entropy Weight: {best_config['entropy_weight']}")
    print(f"  Test Accuracy: {best_config['test_accuracy']:.4f}")
    print(f"{'='*80}\n")
    
    # Save best config separately
    best_config_csv = os.path.join(visualization_dir, 'best_configuration.csv')
    pd.DataFrame([best_config]).to_csv(best_config_csv, index=False)
    print(f"Saved best configuration to: {best_config_csv}")
    
    # Create comparison plots
    try:
        # Plot: Accuracy by normalization method
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Weight & Normalization Sweep Results: {dataset_name} ({gnn_type})', fontsize=14, fontweight='bold')
        
        # 1. Accuracy by normalization method (box plot)
        ax = axes[0, 0]
        valid_results.boxplot(column='test_accuracy', by='normalization', ax=ax)
        ax.set_title('Accuracy Distribution by Normalization Method')
        ax.set_ylabel('Test Accuracy')
        ax.set_xlabel('Normalization Method')
        plt.sca(ax)
        plt.xticks(rotation=45)
        
        # 2. Best accuracy per normalization method
        ax = axes[0, 1]
        norm_best = valid_results.groupby('normalization')['test_accuracy'].max().sort_values(ascending=False)
        norm_best.plot(kind='bar', ax=ax, color='steelblue')
        ax.set_title('Best Accuracy per Normalization Method')
        ax.set_ylabel('Test Accuracy')
        ax.set_xlabel('Normalization Method')
        ax.axhline(y=best_config['test_accuracy'], color='r', linestyle='--', label='Overall Best')
        ax.legend()
        plt.sca(ax)
        plt.xticks(rotation=45)
        
        # 3. Entropy weight sensitivity
        ax = axes[1, 0]
        entropy_analysis = valid_results.groupby('entropy_weight')['test_accuracy'].agg(['mean', 'std'])
        entropy_analysis['mean'].plot(ax=ax, marker='o', linewidth=2, markersize=8, label='Mean Accuracy')
        ax.fill_between(range(len(entropy_analysis)), 
                        entropy_analysis['mean'] - entropy_analysis['std'],
                        entropy_analysis['mean'] + entropy_analysis['std'],
                        alpha=0.3)
        ax.set_title('Accuracy Sensitivity to Entropy Weight')
        ax.set_ylabel('Test Accuracy')
        ax.set_xlabel('Entropy Weight')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 4. Top 10 configurations
        ax = axes[1, 1]
        top10 = valid_results.nlargest(10, 'test_accuracy').copy()
        top10['config'] = (top10['normalization'] + '_' + 
                          top10['h1_weight'].astype(str) + '_' + 
                          top10['h0_weight'].astype(str) + '_' + 
                          top10['entropy_weight'].astype(str))
        top10_sorted = top10.sort_values('test_accuracy', ascending=True)
        ax.barh(range(len(top10_sorted)), top10_sorted['test_accuracy'], color='forestgreen')
        ax.set_yticks(range(len(top10_sorted)))
        ax.set_yticklabels([s[:30] + '...' if len(s) > 30 else s for s in top10_sorted['config']], fontsize=8)
        ax.set_xlabel('Test Accuracy')
        ax.set_title('Top 10 Configurations')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plot_path = os.path.join(visualization_dir, 'weight_norm_comparison.png')
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved comparison plot to: {plot_path}")
    except Exception as e:
        print(f"Warning: Could not create comparison plots: {str(e)[:80]}")
    
    return df_results, best_config

if __name__ == '__main__':
    # Set device - force CPU usage to avoid CUDA issues
    device = torch.device('cpu')
    print(f"Using device: {device}")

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
    print(f"Datasets to process: {', '.join(candidates)}")

    # Experiment configurations (Using Diffusion Distance + Only Topological Features)
    gnn_types = ['GIN', 'GCN', 'SAGE']

    # Run experiments across datasets
    all_summary = []
    for dataset_name in candidates:
        print('\n' + '='*80)
        print(f'Running experiments for dataset: {dataset_name}')
        print('='*80)

        # Run a parameter sweep for research diagnostics: diffusion times 1..10 and thresholds 0.1..0.6
        try:
            df_thr, df_dt, best_thr, best_dt = sweep_parameters(dataset_name=dataset_name, gnn_type='GIN', diffusion_times=list(range(1,51)), ripser_thresholds=list(np.round(np.linspace(0.1,0.6,6),3)), epochs=20, visualization_dir=os.path.join('results_topo_onlyy','sweep_diagnostics'), epoch_values=list(range(30,201,10)))
            print(f"Saved sweep results for {dataset_name} under results_topo_onlyy/sweeps/{dataset_name}")
            if best_thr is not None:
                print(f"  Best threshold: {best_thr[0]} -> acc={best_thr[1]:.4f}")
            if best_dt is not None:
                print(f"  Best diffusion time: t={best_dt[0]} -> acc={best_dt[1]:.4f}")
        except Exception as e:
            print(f"  Warning: sweep failed for {dataset_name}: {str(e)[:120]}")

        for gnn_type in gnn_types:
            print(f"\n--- {gnn_type} on {dataset_name} ---")
            
            # Run WITHOUT curriculum
            print(f"  1. Running WITHOUT curriculum learning...")
            vis_dir_no_curr = os.path.join('results_topo_onlyy', dataset_name, f"{gnn_type}_NoCurriculum")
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
            
            # Run WITH curriculum: try multiple ripser thresholds and take best
            base_thresholds = [0.3, 0.4, 0.5]
            avg_thresholds = sorted(list({(a + b) / 2.0 for i, a in enumerate(base_thresholds) for b in base_thresholds[i+1:]}))
            thresholds = sorted(list(dict.fromkeys(base_thresholds + avg_thresholds)))

            print(f"  2. Running WITH curriculum learning across thresholds: {thresholds}")
            best_curr_acc = None
            best_thresh = None
            for thr in thresholds:
                vis_dir_curr = os.path.join('results_topo_onlyy', dataset_name, f"{gnn_type}_Curriculum_thresh_{thr}")
                os.makedirs(vis_dir_curr, exist_ok=True)
                try:
                    acc_curr_thr, _ = run_experiment(
                        dataset_name=dataset_name,
                        gnn_type=gnn_type,
                        epochs=100,
                        hidden_dim=64,
                        device=device,
                        visualization_dir=vis_dir_curr,
                        ripser_thresh=thr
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

            # Compare
            if acc_no_curr is not None and acc_curr is not None:
                improvement = (acc_curr - acc_no_curr) * 100
                print(f"  ✓ Improvement: {improvement:+.2f}%")

            all_summary.append({
                'dataset': dataset_name,
                'gnn_type': gnn_type,
                'topological_method': 'diffusion_distance_topo_only',
                'best_acc_no_curriculum': acc_no_curr,
                'best_acc_curriculum': acc_curr,
                'best_ripser_thresh': best_thresh,
                'improvement_pct': (acc_curr - acc_no_curr) * 100 if (acc_no_curr is not None and acc_curr is not None) else None
            })

    # Save summary
    summary_df = pd.DataFrame(all_summary)
    os.makedirs('results_topo_onlyy', exist_ok=True)
    summary_csv = os.path.join('results_topo_onlyy', 'topo_curriculum_topo_only_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved detailed summary to: {summary_csv}")

    # Print final comparison table
    print('\n' + '='*80)
    print('FINAL RESULTS COMPARISON: NO CURRICULUM vs WITH CURRICULUM (TOPOLOGICAL FEATURES ONLY)')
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
    
    # Aggregate statistics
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
        
        # Count wins
        wins = (valid_df['improvement_pct'] > 0).sum()
        losses = (valid_df['improvement_pct'] < 0).sum()
        ties = (valid_df['improvement_pct'] == 0).sum()
        print(f"\nCurriculum Learning Wins: {wins} | Losses: {losses} | Ties: {ties}")
    
    print('\n' + '='*80)
    print('Multi-dataset experiments finished.')
    print(f'Summary CSV: {summary_csv}')
    print('='*80)
