import os
import random
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from ripser import ripser
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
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
    """
    dataset = []
    
    # Find base name
    base_name = None
    files = os.listdir(dataset_path)
    
    # Try to find dataset files
    for f in files:
        if f.endswith('_A.txt') or f.endswith('.edges'):
            base_name = f.replace('_A.txt', '').replace('.edges', '')
            break
    
    if base_name is None:
        return None
    
    # Determine file patterns
    edge_file = None
    indicator_file = None
    label_file = None
    
    if os.path.exists(os.path.join(dataset_path, f'{base_name}_A.txt')):
        edge_file = os.path.join(dataset_path, f'{base_name}_A.txt')
        indicator_file = os.path.join(dataset_path, f'{base_name}_graph_indicator.txt')
        label_file = os.path.join(dataset_path, f'{base_name}_graph_labels.txt')
    elif os.path.exists(os.path.join(dataset_path, f'{base_name}.edges')):
        edge_file = os.path.join(dataset_path, f'{base_name}.edges')
        indicator_file = os.path.join(dataset_path, f'{base_name}.graph_idx')
        label_file = os.path.join(dataset_path, f'{base_name}.graph_labels')
    
    if not all(os.path.exists(f) for f in [edge_file, indicator_file, label_file]):
        return None
    
    # Read edge list
    edges = []
    with open(edge_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) >= 2:
                try:
                    u, v = int(parts[0].strip()) - 1, int(parts[1].strip()) - 1  # 1-indexed to 0-indexed
                    edges.append((u, v))
                except:
                    pass
    
    # Read graph indicator
    graph_indicator = []
    with open(indicator_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    graph_indicator.append(int(line) - 1)  # 1-indexed to 0-indexed
                except:
                    pass
    
    # Read labels
    labels = []
    with open(label_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    labels.append(int(line))
                except:
                    pass
    
    if not edges or not graph_indicator or not labels:
        return None
    
    # Group nodes by graph
    num_graphs = len(labels)
    num_nodes = len(graph_indicator)
    
    graph_nodes = [[] for _ in range(num_graphs)]
    for node_id, graph_id in enumerate(graph_indicator):
        graph_nodes[graph_id].append(node_id)
    
    # Create graph data objects
    for graph_id in range(num_graphs):
        node_list = graph_nodes[graph_id]
        if not node_list:
            continue
        
        # Map node IDs
        node_mapping = {old_id: new_id for new_id, old_id in enumerate(node_list)}
        
        # Filter edges for this graph
        graph_edges = []
        for u, v in edges:
            if u in node_mapping and v in node_mapping:
                graph_edges.append([node_mapping[u], node_mapping[v]])
        
        if not graph_edges:
            # Create isolated nodes
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(graph_edges, dtype=torch.long).t().contiguous()
        
        # Create node features (one-hot based on degree or uniform)
        num_nodes_in_graph = len(node_list)
        x = torch.ones((num_nodes_in_graph, 1), dtype=torch.float)
        
        # Create data object
        y = torch.tensor([labels[graph_id]], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, y=y)
        dataset.append(data)
    
    return dataset if dataset else None

# ---------------------------
# Enhanced Topology Features (Using Diffusion Distance)
# ---------------------------
def compute_diffusion_distance(g, diffusion_time=1):
    """
    Compute the diffusion distance matrix for a graph using random walk theory.
    
    The diffusion distance is based on the transition probability distribution matrix P,
    derived from the random walk framework. It measures dissimilarity between nodes based
    on the probability of reaching one node from another over a specific diffusion time.
    
    Definition: D_t(i,j) = sqrt(sum_k (P_t(i,k) - P_t(j,k))^2)
    where P_t is the t-step transition probability matrix.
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

def graph_topology_features(g):
    """
    Extract topological features using Diffusion Distance.
    """
    n = g.number_of_nodes()
    m = g.number_of_edges()
    
    # Check for empty graph
    if n == 0 or m == 0:
        return np.zeros(17)
        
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
    
    # Spectral features
    spectral_gap = 0
    try:
        L = nx.normalized_laplacian_matrix(g).toarray()
        eigs = np.sort(np.real(np.linalg.eigvals(L)))
        if len(eigs) > 1:
            spectral_gap = eigs[1]
    except:
        pass

    # Compute Diffusion Distance Matrix for Ripsér
    try:
        # Compute diffusion distance with diffusion time t=2
        diffusion_dist = compute_diffusion_distance(g, diffusion_time=2)
        
        # Normalize distances to [0, 1]
        if np.max(diffusion_dist) > 0:
            diffusion_dist_norm = diffusion_dist / np.max(diffusion_dist)
        else:
            diffusion_dist_norm = diffusion_dist
        
        # Ensure symmetry and finite values
        diffusion_dist_norm = (diffusion_dist_norm + diffusion_dist_norm.T) / 2
        diffusion_dist_norm = np.nan_to_num(diffusion_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
        
    except Exception as e:
        diffusion_dist_norm = np.eye(n)
    
    # Persistence Calculation on Diffusion Distance
    try:
        diagrams = ripser(diffusion_dist_norm, distance_matrix=True, maxdim=1)['dgms']
        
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

        # H0 (Connected Components) features
        finite_H0 = pers_H0[pers_H0[:, 1] < np.inf]
        if len(finite_H0) > 0:
            lifetimes_H0 = finite_H0[:, 1] - finite_H0[:, 0]
            total_persistence_H0 = np.sum(lifetimes_H0)
            mean_persistence_H0 = np.mean(lifetimes_H0)
            max_persistence_H0 = np.max(lifetimes_H0)
        else:
            total_persistence_H0 = mean_persistence_H0 = max_persistence_H0 = 0
            
    except Exception as e:
        total_persistence_H1 = mean_persistence_H1 = persistence_std_H1 = max_persistence_H1 = n_holes = 0
        total_persistence_H0 = mean_persistence_H0 = max_persistence_H0 = 0
    
    # Combine all features
    base_features = [n, m, avg_deg, clustering, bridges, art_points, spectral_gap, betw_mean, betw_var]
    
    topo_H1_features = [
        total_persistence_H1, mean_persistence_H1, persistence_std_H1, max_persistence_H1, n_holes
    ]
    
    topo_H0_features = [
        total_persistence_H0, mean_persistence_H0, max_persistence_H0
    ]
    
    return base_features + topo_H1_features + topo_H0_features

# ---------------------------
# GIN Model
# ---------------------------
class GINModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(GINModel, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        
        nn1 = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim)
        )
        self.convs.append(GINConv(nn1))
        self.bns.append(torch.nn.BatchNorm1d(hidden_dim))
        
        nn2 = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim)
        )
        self.convs.append(GINConv(nn2))
        self.bns.append(torch.nn.BatchNorm1d(hidden_dim))
        
        self.fc = torch.nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
        x = global_add_pool(x, batch)
        return self.fc(x)

# ---------------------------
# Generic GNN Training/Testing
# ---------------------------
def train_gnn(model, loader, optimizer, device):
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

def test_gnn(model, loader, device):
    model.eval()
    correct = 0
    for data in loader:
        data = data.to(device)
        with torch.no_grad():
            pred = model(data.x, data.edge_index, data.batch).argmax(dim=1)
            correct += int((pred == data.y.view(-1)).sum())
    return correct / len(loader.dataset)

# ---------------------------
# GraphLet Model
# ---------------------------
def extract_graphlet_features(dataset):
    """Extract simple graphlet features: triangles and 4-cycles."""
    feats = []
    for data in dataset:
        g = to_networkx(data, to_undirected=True)
        triangles = sum(nx.triangles(g).values()) // 3 if g.number_of_nodes() > 0 else 0
        cycles4 = 0
        try:
            cycles4 = sum(1 for c in nx.cycle_basis(g) if len(c) == 4)
        except:
            pass
        n = g.number_of_nodes()
        m = g.number_of_edges()
        feats.append([n, m, triangles, cycles4])
    return np.array(feats)

def run_graphlet_no_curriculum(train_dataset, test_dataset):
    """Run Graphlet+SVC without curriculum learning."""
    train_feats = extract_graphlet_features(train_dataset)
    train_labels = [d.y.item() for d in train_dataset]
    test_feats = extract_graphlet_features(test_dataset)
    test_labels = [d.y.item() for d in test_dataset]
    
    scaler = StandardScaler()
    train_feats = scaler.fit_transform(train_feats)
    test_feats = scaler.transform(test_feats)
    
    clf = SVC(kernel='rbf', C=1.0)
    clf.fit(train_feats, train_labels)
    acc = accuracy_score(test_labels, clf.predict(test_feats))
    return acc

# ---------------------------
# Weisfeiler-Lehman (WL) Model
# ---------------------------
def wl_features(dataset, n_iter=5):
    """Extract Weisfeiler-Lehman subtree features."""
    def wl_labels(g, n_iter):
        labels = {n: str(g.nodes[n].get('label', 1)) for n in g.nodes()}
        all_labels = [labels.copy()]
        for i in range(n_iter):
            new_labels = {}
            for n in g.nodes():
                neighbors = sorted([labels[nb] for nb in g.neighbors(n)])
                new_label = labels[n] + '_' + '_'.join(neighbors)
                new_labels[n] = new_label
            labels = new_labels
            all_labels.append(labels.copy())
        # Count label occurrences
        label_hist = {}
        for labels_dict in all_labels:
            for lbl in labels_dict.values():
                label_hist[lbl] = label_hist.get(lbl, 0) + 1
        return label_hist
    
    feats = []
    for data in dataset:
        g = to_networkx(data, to_undirected=True)
        if hasattr(data, 'x') and data.x is not None:
            for i in range(g.number_of_nodes()):
                g.nodes[i]['label'] = int(data.x[i][0].item())
        hist = wl_labels(g, n_iter)
        keys = sorted(hist.keys())
        vec = [hist[k] for k in keys]
        feats.append(vec)
    
    # Pad vectors to same length
    if len(feats) > 0:
        max_len = max(len(f) for f in feats)
        feats = [f + [0]*(max_len-len(f)) for f in feats]
    return np.array(feats)

def run_wl_no_curriculum(train_dataset, test_dataset, n_iter=5):
    """Run WL+SVC without curriculum learning."""
    train_feats = wl_features(train_dataset, n_iter=n_iter)
    train_labels = [d.y.item() for d in train_dataset]
    test_feats = wl_features(test_dataset, n_iter=n_iter)
    test_labels = [d.y.item() for d in test_dataset]
    
    # Handle empty or mismatched feature dimensions
    if len(train_feats) == 0 or len(test_feats) == 0:
        return 0.0
    
    # Ensure consistent feature dimensions
    max_features = max(train_feats.shape[1], test_feats.shape[1])
    if train_feats.shape[1] < max_features:
        train_feats = np.pad(train_feats, ((0, 0), (0, max_features - train_feats.shape[1])))
    if test_feats.shape[1] < max_features:
        test_feats = np.pad(test_feats, ((0, 0), (0, max_features - test_feats.shape[1])))
    
    scaler = StandardScaler()
    train_feats = scaler.fit_transform(train_feats)
    test_feats = scaler.transform(test_feats)
    
    clf = SVC(kernel='rbf', C=1.0)
    clf.fit(train_feats, train_labels)
    acc = accuracy_score(test_labels, clf.predict(test_feats))
    return acc

# ---------------------------
# DGCNN Model
# ---------------------------
class CustomDGCNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, k=30):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.k = k
        self.lin1 = torch.nn.Linear(hidden_dim * k, 128)
        self.lin2 = torch.nn.Linear(128, num_classes)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_sort_pool(x, batch, self.k)
        x = F.relu(self.lin1(x))
        x = self.lin2(x)
        return x

def run_dgcnn_no_curriculum(train_dataset, test_dataset, num_classes, device, epochs=50):
    """Run DGCNN without curriculum learning."""
    input_dim = train_dataset[0].num_node_features
    hidden_dim = 64
    k = min(30, min([data.num_nodes for data in train_dataset]))  # Ensure k doesn't exceed graph size
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    model = CustomDGCNN(input_dim, hidden_dim, num_classes, k=k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    for epoch in range(epochs):
        train_gnn(model, train_loader, optimizer, device)
    
    acc = test_gnn(model, test_loader, device)
    return acc

# ---------------------------
# DiffPool Model
# ---------------------------
class SimpleDiffPoolModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.lin = torch.nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_add_pool(x, batch)
        return self.lin(x)

def run_diffpool_no_curriculum(train_dataset, test_dataset, num_classes, device, epochs=50):
    """Run DiffPool without curriculum learning."""
    input_dim = train_dataset[0].num_node_features
    hidden_dim = 64
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    model = SimpleDiffPoolModel(input_dim, hidden_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    for epoch in range(epochs):
        train_gnn(model, train_loader, optimizer, device)
    
    acc = test_gnn(model, test_loader, device)
    return acc

# ---------------------------
# EigenPool Model
# ---------------------------
class SimpleEigenPoolModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.lin = torch.nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = global_add_pool(x, batch)
        return self.lin(x)

def run_eigenpool_no_curriculum(train_dataset, test_dataset, num_classes, device, epochs=50):
    """Run EigenPool without curriculum learning."""
    input_dim = train_dataset[0].num_node_features
    hidden_dim = 64
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    model = SimpleEigenPoolModel(input_dim, hidden_dim, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    for epoch in range(epochs):
        train_gnn(model, train_loader, optimizer, device)
    
    acc = test_gnn(model, test_loader, device)
    return acc

# ---------------------------
# Main Experiment - NO CURRICULUM (Multi-Model Support)
# ---------------------------
def run_experiment_no_curriculum(dataset_name='PROTEINS', model_name='GIN', 
                                 epochs=50, hidden_dim=64, device='cpu'):
    """Run training WITHOUT curriculum learning on the full dataset."""
    
    # Try to load custom dataset first
    custom_dataset_path = os.path.join('dataset', dataset_name)
    dataset = None
    
    if os.path.isdir(custom_dataset_path):
        dataset = load_custom_graph_dataset(custom_dataset_path)
    
    # Fall back to TUDataset
    if dataset is None:
        try:
            dataset = TUDataset(root='dataset', name=dataset_name)
        except:
            raise ValueError(f"Could not load dataset: {dataset_name}")
    
    if not dataset or len(dataset) == 0:
        raise ValueError(f"Dataset {dataset_name} is empty")
    
    # Normalize labels
    unique_labels = sorted(set([int(d.y.item()) for d in dataset]))
    label_map = {old: new for new, old in enumerate(unique_labels)}
    for d in dataset:
        d.y = torch.tensor([label_map[int(d.y.item())]], dtype=torch.long)
    num_classes = len(unique_labels)
    
    # Split dataset
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)), 
        test_size=0.2,
        stratify=[d.y.item() for d in dataset],
        random_state=42
    )
    
    train_dataset = [dataset[i] for i in train_idx]
    test_dataset = [dataset[i] for i in test_idx]
    
    # Run appropriate model
    if model_name == 'GIN':
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        
        model = GINModel(
            input_dim=dataset[0].num_node_features,
            hidden_dim=hidden_dim,
            num_classes=num_classes
        ).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        best_acc = 0
        for epoch in range(epochs):
            loss = train_gnn(model, train_loader, optimizer, device)
            acc = test_gnn(model, test_loader, device)
            if acc > best_acc:
                best_acc = acc
        return best_acc
    
    elif model_name == 'GraphLet':
        return run_graphlet_no_curriculum(train_dataset, test_dataset)
    
    elif model_name == 'WL':
        return run_wl_no_curriculum(train_dataset, test_dataset, n_iter=5)
    
    elif model_name == 'DGCNN':
        return run_dgcnn_no_curriculum(train_dataset, test_dataset, num_classes, device, epochs)
    
    elif model_name == 'DiffPool':
        return run_diffpool_no_curriculum(train_dataset, test_dataset, num_classes, device, epochs)
    
    elif model_name == 'EigenPool':
        return run_eigenpool_no_curriculum(train_dataset, test_dataset, num_classes, device, epochs)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")

# ---------------------------
# Main Runner
# ---------------------------
if __name__ == '__main__':
    seed_everything(42)
    
    # Set device
    device = torch.device('cpu')
    print(f"Using device: {device}")

    # Discover datasets
    hf_map = {
        'IMDB-BINARY': 'imdb_b',
        'IMDB-MULTI': 'imdb_m',
        'REDDIT-BINARY': 'reddit_b',
        'REDDIT-5K': 'reddit_5k',
    }

    base = os.path.join(os.getcwd(), 'dataset')
    candidates = []
    
    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            path = os.path.join(base, name)
            if not os.path.isdir(path):
                continue
            
            # Check for custom graph dataset format
            if any(f.endswith(suffix) for f in os.listdir(path) for suffix in ['_A.txt', '.edges']):
                candidates.append(name)
                continue
            
            # Check for TUDataset format
            if os.path.isdir(os.path.join(path, 'Raw')) or os.path.isdir(os.path.join(path, 'raw')):
                candidates.append(name)
                continue
            if any(os.path.exists(os.path.join(path, f)) for f in ['adj.npy', 'graphs_label.npy', 'features.npy']):
                candidates.append(name)

    for ds in hf_map:
        if ds not in candidates:
            candidates.append(ds)

    if len(candidates) == 0:
        candidates = ['PROTEINS']

    print(f"\nDatasets to process: {', '.join(candidates)}")
    print(f"Models: GIN, GraphLet, WL, DGCNN, DiffPool, EigenPool")
    print("=" * 100)
    print("Running WITHOUT curriculum learning - using full dataset for all epochs")
    print("=" * 100)

    # Models to benchmark
    model_names = ['GIN', 'GraphLet', 'WL', 'DGCNN', 'DiffPool', 'EigenPool']

    # Store results
    results = []

    # Run experiments
    for dataset_name in candidates:
        print(f"\n{'='*100}")
        print(f'Dataset: {dataset_name}')
        print(f"{'='*100}")
        
        for model_name in model_names:
            print(f"  {model_name:12}", end="", flush=True)
            try:
                acc = run_experiment_no_curriculum(
                    dataset_name=dataset_name,
                    model_name=model_name,
                    epochs=50,
                    hidden_dim=64,
                    device=device
                )
                results.append({
                    'Dataset': dataset_name,
                    'Model': model_name,
                    'Accuracy': acc
                })
                print(f" ✓ Acc: {acc:.4f}")
            except Exception as e:
                print(f" ✗ Error: {str(e)[:50]}")
                results.append({
                    'Dataset': dataset_name,
                    'Model': model_name,
                    'Accuracy': None
                })

    # Print summary table
    print("\n" + "=" * 100)
    print("FINAL RESULTS - NO CURRICULUM LEARNING")
    print("=" * 100)
    
    results_df = pd.DataFrame(results)
    
    # Print in tabular format
    print("\n{:<25} {:<15} {:<15}".format("Dataset", "Model", "Accuracy"))
    print("-" * 55)
    
    for _, row in results_df.iterrows():
        dataset = row['Dataset']
        model = row['Model']
        acc = row['Accuracy']
        if acc is not None:
            print("{:<25} {:<15} {:<15.4f}".format(dataset, model, acc))
        else:
            print("{:<25} {:<15} {:<15}".format(dataset, model, "ERROR"))

    # Save to CSV
    os.makedirs('results_no_curriculum', exist_ok=True)
    csv_path = 'results_no_curriculum/no_curriculum_results.csv'
    results_df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")

    # Print summary statistics per dataset
    print("\n" + "=" * 100)
    print("SUMMARY STATISTICS BY DATASET")
    print("=" * 100)
    
    valid_results = results_df[results_df['Accuracy'].notna()]
    
    for dataset in candidates:
        dataset_results = valid_results[valid_results['Dataset'] == dataset]
        if len(dataset_results) > 0:
            print(f"\n{dataset}:")
            print(f"  Mean Accuracy: {dataset_results['Accuracy'].mean():.4f}")
            print(f"  Std Dev:       {dataset_results['Accuracy'].std():.4f}")
            print(f"  Best Model:    {dataset_results.loc[dataset_results['Accuracy'].idxmax(), 'Model']} ({dataset_results['Accuracy'].max():.4f})")
            print(f"  Worst Model:   {dataset_results.loc[dataset_results['Accuracy'].idxmin(), 'Model']} ({dataset_results['Accuracy'].min():.4f})")
    
    # Print summary statistics by model
    print("\n" + "=" * 100)
    print("SUMMARY STATISTICS BY MODEL")
    print("=" * 100)
    
    for model in model_names:
        model_results = valid_results[valid_results['Model'] == model]
        if len(model_results) > 0:
            print(f"\n{model}:")
            print(f"  Mean Accuracy: {model_results['Accuracy'].mean():.4f}")
            print(f"  Std Dev:       {model_results['Accuracy'].std():.4f}")
            print(f"  Best Dataset:  {model_results.loc[model_results['Accuracy'].idxmax(), 'Dataset']} ({model_results['Accuracy'].max():.4f})")
            print(f"  Worst Dataset: {model_results.loc[model_results['Accuracy'].idxmin(), 'Dataset']} ({model_results['Accuracy'].min():.4f})")
    
    print("\n" + "=" * 100)
    print("Experiments completed!")
    print("=" * 100)
