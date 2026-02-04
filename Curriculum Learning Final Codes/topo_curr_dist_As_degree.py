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
from torch_geometric.data import DataLoader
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
# Enhanced Topology Features (MODIFIED to use Nodal Features)
# ---------------------------
def graph_topology_features(g):
    """
    Extract topological features (Persistence Diagrams) using Nodal Feature Space.
    
    The distance for Ripsér is the Euclidean distance between nodal feature vectors
    (Degree, Avg. Neighbor Degree, Local Clustering Coefficient), which is fast 
    to compute and scales well for large numbers of sparse graphs.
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

    # 2. --- Nodal Feature Matrix X for Ripsér (O(|E|)) ---
    
    # Feature 1: Degree
    feature_degree = degs
    
    # Feature 2: Average Neighbor Degree (requires O(|E|) loop over neighbors)
    feature_avg_neighbor_deg = np.array([np.mean([degs[j] for j in g.neighbors(i)]) for i in range(n)])
    
    # Feature 3: Local Clustering Coefficient
    feature_cc = np.array(list(clustering_dict.values()))
    
    # Combine nodal features (N x k matrix, k=3)
    X = np.stack([feature_degree, feature_avg_neighbor_deg, feature_cc], axis=1)

    # Normalize nodal features to ensure equal contribution to Euclidean distance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. --- Persistence Calculation on Feature Space (O(N^2) or better) ---
    
    try:
        # ripser(X_scaled) uses Euclidean distance between rows of X_scaled
        diagrams = ripser(X_scaled, maxdim=1)['dgms']
        
        pers_H0 = diagrams[0]
        pers_H1 = diagrams[1]
        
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
    base_features = [n, m, avg_deg, clustering, bridges, art_points, spectral_gap, betw_mean, betw_var]
    
    topo_H1_features = [
        total_persistence_H1, mean_persistence_H1, persistence_std_H1, max_persistence_H1, n_holes
    ]
    
    topo_H0_features = [
        total_persistence_H0, mean_persistence_H0, max_persistence_H0
    ]
    
    return base_features + topo_H1_features + topo_H0_features

def compute_difficulty(dataset): # Removed 'thresholds' parameter
    """Compute graph difficulty scores using Nodal Feature persistent topological features."""
    diffs = []
    features_list = []
    
    for data in tqdm(dataset, desc='Computing difficulty'):
        g = to_networkx(data, to_undirected=True)
        feats = graph_topology_features(g) 
        diffs.append(feats)
        features_list.append(feats)
    
    # Create meaningful column names (UPDATED)
    base_cols = ['n','m','avg_deg','clustering','bridges','art_points','spectral_gap','betw_mean','betw_var']
    topo_cols = [
        'total_pers_H1', 'mean_pers_H1', 'std_pers_H1', 'max_pers_H1', 'n_holes',
        'total_pers_H0', 'mean_pers_H0', 'max_pers_H0'
    ]
    
    df = pd.DataFrame(diffs, columns=base_cols + topo_cols)
    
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
def run_experiment(dataset_name='PROTEINS', gnn_type='GIN', 
                  epochs=100, hidden_dim=64, device='cpu', visualization_dir='results_dist'): # Removed thresholds
    """Run curriculum learning experiment with visualization."""
    
    # Create directories
    os.makedirs(visualization_dir, exist_ok=True)
    
    # Load dataset
    dataset = TUDataset(root='dataset', name=dataset_name)
    
    # Compute difficulties with Nodal Feature Persistence
    difficulties, features_df, features_list = compute_difficulty(dataset) 
    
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
    
    # Initialize model
    model = GNN(
        input_dim=dataset.num_features,
        hidden_dim=hidden_dim,
        num_classes=dataset.num_classes,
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

if __name__ == '__main__':
    # Set device - force CPU usage to avoid CUDA issues
    device = torch.device('cpu')
    print(f"Using device: {device}")

    # Run experiments on multiple datasets
    candidates = ['PROTEINS','IMDB-BINARY','IMDB-MULTI']
    print(f"Datasets to process: {', '.join(candidates)}")

    # Experiment configurations (UPDATED - removed threshold_sets)
    gnn_types = ['GIN', 'GCN', 'SAGE']

    # Run experiments across datasets
    all_summary = []
    for dataset_name in candidates:
        print('\n' + '='*80)
        print(f'Running experiments for dataset: {dataset_name}')
        print('='*80)

        for gnn_type in gnn_types:
            # Removed loop over thresholds
            print(f"\nRunning {gnn_type} on {dataset_name} with PD Nodal Features")
            vis_dir = os.path.join('results_dist', dataset_name, f"{gnn_type}_PD_Features")
            os.makedirs(vis_dir, exist_ok=True)
            try:
                acc, exp_results = run_experiment(
                    dataset_name=dataset_name,
                    gnn_type=gnn_type,
                    epochs=100,
                    hidden_dim=64,
                    device=device,
                    visualization_dir=vis_dir
                )
            except Exception as e:
                print(f"Error running experiment: {e}")
                acc = None
                exp_results = None

            all_summary.append({
                'dataset': dataset_name,
                'gnn_type': gnn_type,
                'topological_method': 'PD_Nodal_Features', # Updated key for clarity
                'best_acc': acc,
            })

    # Save summary
    summary_df = pd.DataFrame(all_summary)
    os.makedirs('results_dist', exist_ok=True)
    summary_csv = os.path.join('results_dist', 'topo_curriculum_nodal_PD_summary.csv')
    summary_df.to_csv(summary_csv, index=False)
    print(f"\nSaved summary to: {summary_csv}")

    print('\nMulti-dataset experiments finished. Summary CSV saved.')
    print('Results stored in results_dist/PROTEINS/, results_dist/REDDIT-BINARY/, and results_dist/IMDB-BINARY/')