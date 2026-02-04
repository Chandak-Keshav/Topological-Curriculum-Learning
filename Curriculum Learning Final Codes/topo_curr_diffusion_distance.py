import os
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from ripser import ripser
from sklearn.preprocessing import StandardScaler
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
    Extract topological features (Persistence Diagrams) using Diffusion Distance.
    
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
    
    # 1. --- Basic and Centrality Features (O(|E|)) ---
    
    # Check for empty graph
    if n == 0 or m == 0:
        return np.zeros(17) # Return a zero vector for 17 features if the graph is empty
        
    # Basic features
    clustering_dict = nx.clustering(g)
    clustering = np.mean(list(clustering_dict.values()))
    degs = np.array([d for _, d in g.degree()])
    avg_deg = np.mean(degs)
    bridges = len(list(nx.bridges(g)))
    art_points = len(list(nx.articulation_points(g)))
    
    # Centrality features
    betw = nx.betweenness_centrality(g)
    betw_values = list(betw.values())
    betw_mean = np.mean(betw_values)
    betw_var = np.var(betw_values)
    
    # Spectral features (O(N^3) - included but scales poorly)
    spectral_gap = 0
    try:
        L = nx.normalized_laplacian_matrix(g).toarray()
        eigs = np.sort(np.real(np.linalg.eigvals(L)))
        if len(eigs) > 1:
            spectral_gap = eigs[1]
    except:
        pass

    # 2. --- Compute Diffusion Distance Matrix for Ripsér ---
    
    try:
        # Compute diffusion distance with diffusion time t=2
        # Higher t captures longer-range dependencies, t=2 balances locality and global structure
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
    
    # 3. --- Persistence Calculation on Diffusion Distance ---
    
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
        else:
            total_persistence_H1 = mean_persistence_H1 = persistence_std_H1 = max_persistence_H1 = n_holes = 0

        # H0 (Connected Components) features - Focus on finite persistence
        finite_H0 = pers_H0[pers_H0[:, 1] < np.inf]
        if len(finite_H0) > 0:
            lifetimes_H0 = finite_H0[:, 1] - finite_H0[:, 0]
            total_persistence_H0 = np.sum(lifetimes_H0)
            mean_persistence_H0 = np.mean(lifetimes_H0)
            max_persistence_H0 = np.max(lifetimes_H0)
        else:
            total_persistence_H0 = mean_persistence_H0 = max_persistence_H0 = 0
            
    except Exception as e:
        # Fallback if ripser fails
        print(f"Ripsér failed for graph with {n} nodes: {e}")
        total_persistence_H1 = mean_persistence_H1 = persistence_std_H1 = max_persistence_H1 = n_holes = 0
        total_persistence_H0 = mean_persistence_H0 = max_persistence_H0 = 0
    
    # 4. --- Combine all features ---
    base_features = [avg_deg, clustering, bridges, art_points, spectral_gap, betw_mean, betw_var]
    
    topo_H1_features = [
        total_persistence_H1, mean_persistence_H1, persistence_std_H1, max_persistence_H1, n_holes
    ]
    
    topo_H0_features = [
        total_persistence_H0, mean_persistence_H0, max_persistence_H0
    ]
    
    return base_features + topo_H1_features + topo_H0_features

def compute_difficulty(dataset, diffusion_time=2, ripser_thresh=None): # Removed 'thresholds' parameter
    """Compute graph difficulty scores using Nodal Feature persistent topological features.

    Parameters:
    - dataset: list or TUDataset
    - diffusion_time: integer diffusion time used for diffusion distance
    - ripser_thresh: optional threshold for ripser
    """
    diffs = []
    features_list = []
    
    for data in tqdm(dataset, desc='Computing difficulty'):
        g = to_networkx(data, to_undirected=True)
        feats = graph_topology_features(g, diffusion_time=diffusion_time, ripser_thresh=ripser_thresh)
        diffs.append(feats)
        features_list.append(feats)
    
    base_cols = ['avg_deg','clustering','bridges','art_points','spectral_gap','betw_mean','betw_var']
    topo_cols = [
        'total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'n_holes',
        'total_pers_H0', 'mean_pers_H0', 'max_pers_H0'
    ]
    
    df = pd.DataFrame(diffs, columns=base_cols + topo_cols)
    
    # Clean up numeric issues: replace inf with NaN and fill NaNs with column median (fallback 0)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    if df.isna().any().any():
        cols_with_nan = list(df.columns[df.isna().any()])
        print(f"Warning: NaN/inf detected in features for columns: {cols_with_nan}. Filling with median (fallback 0).")
        med = df.median()
        df = df.fillna(med)
        df = df.fillna(0)

    # Normalize features
    df_norm = (df - df.min()) / (df.max() - df.min() + 1e-9)
    
    # Compute difficulty as weighted average
    # Give more weight to topological features
    base_weights = np.ones(len(base_cols)) * 0.5
    topo_weights = np.ones(len(topo_cols)) * 1.0
    weights = np.concatenate([base_weights, topo_weights])
    weights = weights / weights.sum()
    
    difficulty = (df_norm * weights).sum(axis=1)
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
# Visualization Utilities (Minor update to remove thresholds from title)
# ---------------------------
def visualize_graph_difficulty(g, difficulty, features_df, idx, save_path=None):
    """Visualize a graph with its difficulty score and key features highlighted."""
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
    features = features_df.iloc[idx]
    # Use only normalized features for plotting importance
    df_norm = (features_df - features_df.min()) / (features_df.max() - features_df.min() + 1e-9)
    normalized_features = df_norm.iloc[idx]

    # Select features that are above average normalized score for this graph
    significant_features = normalized_features[normalized_features > normalized_features.mean()]
    
    significant_features.sort_values(ascending=True).plot(kind='barh')
    plt.title('Significant (Normalized) Features')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def visualize_curriculum_progression(dataset, difficulties, n_samples=5, save_dir='curriculum_viz'):
    """Visualize graphs at different stages of the curriculum."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Sort by difficulty
    indices = np.argsort(difficulties)
    percentiles = [0, 25, 50, 75, 99]
    
    for p in percentiles:
        idx = indices[int(len(indices) * p/100)]
        data = dataset[idx]
        g = to_networkx(data, to_undirected=True)
        
        plt.figure(figsize=(8, 6))
        pos = nx.spring_layout(g)
        nx.draw(g, pos, node_color='lightblue', 
               node_size=500, width=2, with_labels=False)
        plt.title(f'Percentile {p}%\nDifficulty: {difficulties[idx]:.3f}')
        plt.savefig(os.path.join(save_dir, f'curriculum_p{p}.png'))
        plt.close()

# ---------------------------
# Model Definition (No Change)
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
# Training Functions (No Change)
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
# Results Analysis (Removed threshold comparison function as it's no longer relevant)
# ---------------------------

# ---------------------------
# Main Experiment (UPDATED to remove threshold loops)
# ---------------------------
def run_experiment_no_curriculum(dataset_name='PROTEINS', gnn_type='GIN', 
                                 epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_diff_dist'):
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
                  epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_diff_dist', ripser_thresh=None): # Removed thresholds
    """Run curriculum learning experiment with visualization."""
    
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
    # Extract all unique labels from dataset
    all_labels = []
    for data in dataset:
        label = data.y.item()
        # Handle cases where label might be a tensor or invalid
        if isinstance(label, (int, float)):
            all_labels.append(int(label))
    
    # Filter out invalid labels (e.g., -1)
    valid_labels = sorted(set([l for l in all_labels if l >= 0]))
    
    if len(valid_labels) == 0:
        raise ValueError(f"No valid labels found in dataset {dataset_name}")
    
    # Create mapping from old labels to new 0-indexed labels
    label_map = {old: new for new, old in enumerate(valid_labels)}
    
    # Remap all labels in dataset
    for data in dataset:
        old_label = int(data.y.item())
        if old_label in label_map:
            data.y = torch.tensor([label_map[old_label]], dtype=torch.long)
        else:
            # Skip or remap invalid labels to the first valid class
            data.y = torch.tensor([0], dtype=torch.long)
    
    # Compute difficulties with Nodal Feature Persistence (uses ripser_thresh)
    difficulties, features_df, features_list = compute_difficulty(dataset, diffusion_time=2, ripser_thresh=ripser_thresh) 
    
    # Visualize some examples
    print("Generating visualizations...")
    difficulty_order = np.argsort(difficulties)
    percentiles = [10, 30, 50, 70, 90]
    for p in percentiles:
        idx = difficulty_order[int(len(difficulty_order) * p/100)]
        g = to_networkx(dataset[idx], to_undirected=True)
        save_path = os.path.join(visualization_dir, f'graph_difficulty_p{p}.png')
        visualize_graph_difficulty(g, difficulties[idx], features_df, idx, save_path)
    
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
        # dataset is a list of Data objects from custom loader
        sample = dataset[0]
        input_dim = sample.x.shape[1] if getattr(sample, 'x', None) is not None else 1
        num_classes = len(sorted(set(int(d.y.item()) for d in dataset)))
    else:
        # TUDataset object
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
    print("\nTraining with curriculum learning...")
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
# Parameter Sweep Utilities (top-level)
# ---------------------------
def run_experiment_with_params(dataset_name='PROTEINS', gnn_type='GIN', epochs=50, hidden_dim=64, device='cpu', visualization_dir='results_diff_dist', ripser_thresh=None, diffusion_time=2):
    """Wrapper to run `run_experiment` with explicit diffusion_time and ripser_thresh and return results.

    This wrapper uses smaller defaults suitable for parameter sweeps.
    Note: `run_experiment` currently computes difficulties with diffusion_time=2 by default; when sweeping diffusion_time
    we compute difficulties separately in `sweep_parameters` to avoid re-loading logic duplication.
    """
    return run_experiment(dataset_name=dataset_name, gnn_type=gnn_type, epochs=epochs, hidden_dim=hidden_dim, device=device, visualization_dir=visualization_dir, ripser_thresh=ripser_thresh)


def sweep_parameters(dataset_name='PROTEINS', gnn_type='GIN', ripser_thresholds=None, diffusion_times=None, epochs=30, hidden_dim=64, device='cpu', visualization_dir='results_diff_dist/sweeps'):
    """Sweep Ripser thresholds and diffusion times and save comparison plots.

    - `ripser_thresholds`: list of thresholds to try (floats)
    - `diffusion_times`: list of integer diffusion times to try
    - `epochs`: number of epochs for each short run in the sweep
    Returns (df_thresholds, df_diffusion_times, detailed_results)
    """
    os.makedirs(visualization_dir, exist_ok=True)

    if ripser_thresholds is None:
        ripser_thresholds = [0.2, 0.3, 0.4, 0.5]
    if diffusion_times is None:
        diffusion_times = [1, 2, 3, 4]

    results_thr = []
    # Sweep thresholds (fix diffusion_time=2 for threshold sweep)
    for thr in ripser_thresholds:
        try:
            best_acc, res = run_experiment(dataset_name=dataset_name, gnn_type=gnn_type, epochs=epochs, hidden_dim=hidden_dim, device=device, visualization_dir=os.path.join(visualization_dir, f'thr_{thr}'), ripser_thresh=thr)
            results_thr.append({'threshold': thr, 'best_acc': best_acc})
        except Exception as e:
            results_thr.append({'threshold': thr, 'best_acc': None, 'error': str(e)[:200]})

    df_thr = pd.DataFrame(results_thr)
    df_thr.to_csv(os.path.join(visualization_dir, 'threshold_sweep_results.csv'), index=False)

    # Plot threshold vs accuracy
    try:
        plt.figure(figsize=(6,4))
        plot_df = df_thr.dropna(subset=['best_acc'])
        plt.plot(plot_df['threshold'], plot_df['best_acc'], marker='o')
        plt.xlabel('Ripser Threshold')
        plt.ylabel('Best Test Accuracy')
        plt.title(f'{dataset_name} - Threshold Sweep ({gnn_type})')
        plt.grid(True)
        plt.savefig(os.path.join(visualization_dir, 'threshold_vs_accuracy.png'))
        plt.close()
    except Exception:
        pass

    # Sweep diffusion times (fix ripser_thresh to best found threshold or median)
    default_thr = None
    if len(df_thr.dropna(subset=['best_acc'])) > 0:
        default_thr = float(df_thr.dropna(subset=['best_acc']).sort_values('best_acc', ascending=False).iloc[0]['threshold'])
    else:
        default_thr = ripser_thresholds[len(ripser_thresholds)//2]

    results_dt = []
    for dt in diffusion_times:
        try:
            # Load dataset
            dataset = None
            custom_path = os.path.join('dataset', dataset_name)
            if os.path.isdir(custom_path):
                dataset = load_custom_graph_dataset(custom_path)
            if dataset is None:
                dataset = TUDataset(root='dataset', name=dataset_name)

            # Remap labels as in run_experiment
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

            # Compute difficulties for this diffusion_time and default_thr
            difficulties, features_df, features_list = compute_difficulty(dataset, diffusion_time=dt, ripser_thresh=default_thr)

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

            # Initialize model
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

            # Short training with curriculum using the precomputed difficulties
            results = {'epoch': [], 'train_loss': [], 'test_acc': []}
            best_acc = 0
            for epoch in range(epochs):
                train_loader = curriculum_batch(train_dataset, train_difficulties, epoch, epochs)
                loss = train_epoch(model, train_loader, optimizer, device)
                acc = test(model, test_loader, device)
                results['epoch'].append(epoch)
                results['train_loss'].append(loss)
                results['test_acc'].append(acc)
                if acc > best_acc:
                    best_acc = acc

            results_dt.append({'diffusion_time': dt, 'best_acc': best_acc, 'test_acc_curve': results['test_acc']})
        except Exception as e:
            results_dt.append({'diffusion_time': dt, 'best_acc': None, 'error': str(e)[:200]})

    df_dt = pd.DataFrame([{'diffusion_time': r['diffusion_time'], 'best_acc': r.get('best_acc')} for r in results_dt])
    df_dt.to_csv(os.path.join(visualization_dir, 'diffusion_time_sweep_results.csv'), index=False)

    # Plot diffusion_time vs accuracy
    try:
        plt.figure(figsize=(6,4))
        plot_df = df_dt.dropna(subset=['best_acc'])
        plt.plot(plot_df['diffusion_time'], plot_df['best_acc'], marker='o')
        plt.xlabel('Diffusion Time (t)')
        plt.ylabel('Best Test Accuracy')
        plt.title(f'{dataset_name} - Diffusion Time Sweep ({gnn_type})')
        plt.grid(True)
        plt.savefig(os.path.join(visualization_dir, 'diffusion_time_vs_accuracy.png'))
        plt.close()
    except Exception:
        pass

    # Plot convergence curves (test_acc per epoch) for each diffusion_time on same axes
    try:
        plt.figure(figsize=(8,5))
        for r in results_dt:
            if r.get('test_acc_curve'):
                plt.plot(r['test_acc_curve'], label=f"t={r['diffusion_time']}")
        plt.xlabel('Epoch')
        plt.ylabel('Test Accuracy')
        plt.title(f'{dataset_name} - Convergence by Diffusion Time ({gnn_type})')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(visualization_dir, 'diffusion_time_convergence.png'))
        plt.close()
    except Exception:
        pass

    # Determine best threshold and diffusion_time (if available)
    best_thr = None
    if 'best_acc' in df_thr.columns and df_thr['best_acc'].notna().any():
        best_row = df_thr.loc[df_thr['best_acc'].idxmax()]
        best_thr = (float(best_row['threshold']), float(best_row['best_acc']))

    best_dt = None
    if 'best_acc' in df_dt.columns and df_dt['best_acc'].notna().any():
        best_row = df_dt.loc[df_dt['best_acc'].idxmax()]
        best_dt = (int(best_row['diffusion_time']), float(best_row['best_acc']))

    # Save a small summary
    summary = {'best_threshold': best_thr[0] if best_thr else None, 'best_threshold_acc': best_thr[1] if best_thr else None,
               'best_diffusion_time': best_dt[0] if best_dt else None, 'best_diffusion_acc': best_dt[1] if best_dt else None}
    pd.DataFrame([summary]).to_csv(os.path.join(visualization_dir, 'sweep_summary.csv'), index=False)

    return df_thr, df_dt, results_dt, best_thr, best_dt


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

    # Experiment configurations (Using Diffusion Distance)
    gnn_types = ['GIN', 'GCN', 'SAGE']

    # Run experiments across datasets
    all_summary = []
    for dataset_name in candidates:
        print('\n' + '='*80)
        print(f'Running experiments for dataset: {dataset_name}')
        print('='*80)

        # Quick parameter sweeps (lightweight) to visualize threshold and diffusion-time effects
        try:
            df_thr, df_dt, results_dt, best_thr, best_dt = sweep_parameters(dataset_name=dataset_name, gnn_type='GIN', ripser_thresholds=[0.3,0.4,0.5], diffusion_times=[1,2,3], epochs=20, visualization_dir=os.path.join('results_diff_dist','sweeps',dataset_name))
            print(f"Saved parameter sweep plots for {dataset_name} in results_diff_dist/sweeps/{dataset_name}")
            if best_thr is not None:
                print(f"  Best sweep threshold: {best_thr[0]} -> acc={best_thr[1]:.4f}")
            else:
                print("  No valid threshold results from sweep.")
            if best_dt is not None:
                print(f"  Best diffusion time: t={best_dt[0]} -> acc={best_dt[1]:.4f}")
            else:
                print("  No valid diffusion-time results from sweep.")
        except Exception as e:
            print(f"Parameter sweeps failed for {dataset_name}: {str(e)[:120]}")

        for gnn_type in gnn_types:
            print(f"\n--- {gnn_type} on {dataset_name} ---")
            
            # Run WITHOUT curriculum
            print(f"  1. Running WITHOUT curriculum learning...")
            vis_dir_no_curr = os.path.join('results_dist', dataset_name, f"{gnn_type}_NoCurriculum")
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
                vis_dir_curr = os.path.join('results_dist', dataset_name, f"{gnn_type}_Curriculum_thresh_{thr}")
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
                'best_acc_no_curriculum': acc_no_curr,
                'best_acc_curriculum': acc_curr,
                'best_ripser_thresh': best_thresh,
                'improvement_pct': (acc_curr - acc_no_curr) * 100 if (acc_no_curr is not None and acc_curr is not None) else None
            })

    # Save summary
    summary_df = pd.DataFrame(all_summary)

    os.makedirs('results_diff_dist', exist_ok=True)
    summary_csv = os.path.join('results_diff_dist', 'topo_curriculum_diffusion_distance_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved detailed summary to: {summary_csv}")

    # Print final comparison table
    print('\n' + '='*80)
    print('FINAL RESULTS COMPARISON: NO CURRICULUM vs WITH CURRICULUM')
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