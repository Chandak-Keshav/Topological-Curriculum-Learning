import os
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from collections import defaultdict, Counter
from tqdm import tqdm
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. Configuration & Hyperparameters
# ==========================================

CONFIG = {
    # Random Walk Parameters (Increased for better coverage/accuracy)
    "WALK_LENGTH": 12,        
    "NUM_WALKS": 50,          
    "TOP_K_WALKS": 100,       # Vocabulary size for frequent anonymous walks
    
    # Model Parameters
    "HIDDEN_DIM": 64,         
    "DROPOUT": 0.5,
    "GNN_LAYERS": 5,          # Deeper network for complex graphs
    "LEARNING_RATE": 0.001,
    "EPOCHS": 100,
    "BATCH_SIZE": 32
}

# ==========================================
# 2. Data Loader
# ==========================================

def load_tu_dataset(dataset_name, root_dir="dataset"):
    """
    Loads TUDataset (e.g., NCI1) from local folder.
    """
    folder = os.path.join(root_dir, dataset_name)
    prefix = dataset_name
    
    # Handle naming variations
    if not os.path.exists(folder):
        if dataset_name == "NCI1" and os.path.exists(os.path.join(root_dir, "NCI-1")):
            folder = os.path.join(root_dir, "NCI-1")
            prefix = "NCI-1"
        elif dataset_name == "NCI109" and os.path.exists(os.path.join(root_dir, "NCI-109")):
            folder = os.path.join(root_dir, "NCI-109")
            prefix = "NCI-109"
    
    adj_file = os.path.join(folder, f"{prefix}_A.txt")
    ind_file = os.path.join(folder, f"{prefix}_graph_indicator.txt")
    lbl_file = os.path.join(folder, f"{prefix}_graph_labels.txt")
    node_lbl_file = os.path.join(folder, f"{prefix}_node_labels.txt")

    if not os.path.exists(adj_file):
        raise FileNotFoundError(f"Dataset files for {dataset_name} not found.")

    edges = np.loadtxt(adj_file, delimiter=',', dtype=int) - 1
    graph_indicator = np.loadtxt(ind_file, delimiter=',', dtype=int) - 1
    graph_labels = np.loadtxt(lbl_file, delimiter=',', dtype=int)
    
    # Load Node Labels if available (crucial for NCI1/Enzymes)
    if os.path.exists(node_lbl_file):
        node_labels = np.loadtxt(node_lbl_file, delimiter=',', dtype=int)
        # Shift to 0-index if needed
        if node_labels.min() > 0:
            node_labels = node_labels - node_labels.min()
    else:
        node_labels = None

    num_graphs = len(graph_labels)
    graphs = []
    
    node_map = defaultdict(list)
    for node_id, graph_id in enumerate(graph_indicator):
        node_map[graph_id].append(node_id)

    print(f"[{dataset_name}] Constructing NetworkX graphs...")
    for i in tqdm(range(num_graphs)):
        G = nx.Graph()
        nodes = node_map[i]
        G.add_nodes_from(nodes)
        
        # Add node features (labels)
        if node_labels is not None:
            feat_dict = {n: node_labels[n] for n in nodes}
            nx.set_node_attributes(G, feat_dict, 'feat')
        
        G.graph['label'] = graph_labels[i]
        graphs.append(G)

    for u, v in edges:
        g_u = graph_indicator[u]
        g_v = graph_indicator[v]
        if g_u == g_v:
            graphs[g_u].add_edge(u, v)

    # Relabel to 0..N-1
    processed = []
    max_node_label = 0
    for G in graphs:
        # Extract features before relabeling
        feats = []
        if node_labels is not None:
            # Get features in order of nodes
            raw_nodes = sorted(list(G.nodes()))
            feats = [G.nodes[n]['feat'] for n in raw_nodes]
            if feats:
                max_node_label = max(max_node_label, max(feats))
        
        G_rel = nx.convert_node_labels_to_integers(G, first_label=0)
        G_rel.graph['node_feats'] = feats
        G_rel.graph['label'] = G.graph['label']
        processed.append(G_rel)

    return processed, graph_labels, max_node_label + 1

# ==========================================
# 3. Enhanced Random Walk Module
# ==========================================

class AnonymousWalkEngine:
    """
    Generates 'Bag of Anonymous Walks' features.
    """
    def __init__(self, walk_length, num_walks, top_k):
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.top_k = top_k
        self.global_vocab = Counter()

    def get_anonymous_pattern(self, walk):
        # Convert node sequence to anonymous pattern (1, 2, 1, 3...)
        mapping = {}
        pattern = []
        for node in walk:
            if node not in mapping:
                mapping[node] = len(mapping) + 1
            pattern.append(mapping[node])
        return tuple(pattern)

    def precompute_vocabulary(self, graphs):
        print("   Mining global anonymous walk vocabulary...")
        # Mine walks from all graphs to find the most frequent ones (Global Vocabulary)
        for G in tqdm(graphs):
            nodes = list(G.nodes())
            if not nodes: continue
            
            # Dynamic sampling based on graph size to avoid oversampling small graphs
            # and undersampling large ones
            iter_count = min(self.num_walks, len(nodes) * 5)
            
            for _ in range(iter_count):
                start = np.random.choice(nodes)
                walk = [start]
                for _ in range(self.walk_length - 1):
                    curr = walk[-1]
                    neighbors = list(G.neighbors(curr))
                    if not neighbors: break
                    walk.append(np.random.choice(neighbors))
                
                if len(walk) == self.walk_length:
                    pat = self.get_anonymous_pattern(walk)
                    self.global_vocab[pat] += 1
        
        # Select Top K most frequent walks
        self.common_walks = [w for w, c in self.global_vocab.most_common(self.top_k)]
        self.walk_to_idx = {w: i for i, w in enumerate(self.common_walks)}
        print(f"   Vocabulary built with {len(self.common_walks)} unique patterns.")

    def get_graph_features(self, G):
        # Generate feature vector for a single graph
        nodes = list(G.nodes())
        vec = np.zeros(self.top_k, dtype=np.float32)
        if not nodes: return vec
        
        # Consistent sampling
        for _ in range(self.num_walks):
            start = np.random.choice(nodes)
            walk = [start]
            for _ in range(self.walk_length - 1):
                neighbors = list(G.neighbors(walk[-1]))
                if not neighbors: break
                walk.append(np.random.choice(neighbors))
            
            if len(walk) == self.walk_length:
                pat = self.get_anonymous_pattern(walk)
                if pat in self.walk_to_idx:
                    vec[self.walk_to_idx[pat]] += 1
        
        # Normalize to create a probability distribution
        if vec.sum() > 0:
            vec = vec / vec.sum()
        return vec

# ==========================================
# 4. Hybrid GNN Model
# ==========================================

class HybridGNN(nn.Module):
    """
    Combines GIN (Graph Isomorphism Network) with Anonymous Walk Features.
    """
    def __init__(self, input_dim, walk_feat_dim, hidden_dim, output_dim, num_layers=3):
        super(HybridGNN, self).__init__()
        
        self.num_layers = num_layers
        
        # Node Embedding (for discrete node labels)
        self.node_embedding = nn.Embedding(input_dim, hidden_dim)
        
        # GIN Layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(mlp)
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
            
        # Walk Feature Encoder (MLP)
        self.walk_encoder = nn.Sequential(
            nn.Linear(walk_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Classifier
        # Input is hidden_dim (from GNN) + hidden_dim (from Walks)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(CONFIG["DROPOUT"]),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, adj_list, node_feats, walk_feats, batch_indices):
        """
        adj_list: Sparse Block Diagonal Adjacency
        node_feats: Tensor of node indices [TotalNodes]
        walk_feats: Tensor of walk vectors [BatchSize, WalkDim]
        batch_indices: Tensor mapping nodes to graph ID [TotalNodes]
        """
        # 1. Embed Nodes
        h = self.node_embedding(node_feats) # [TotalNodes, Hidden]
        
        # 2. GIN Message Passing 
        # Manual sparse matrix multiplication implementation to avoid external GNN lib dependencies
        
        for i in range(self.num_layers):
            # Aggregation: A * H
            aggregated = torch.sparse.mm(adj_list, h) 
            
            # GIN update: MLP(H + Aggregated) (eps=0 for simplicity)
            h_in = h + aggregated
            h = self.convs[i](h_in)
            h = self.batch_norms[i](h)
            h = F.relu(h)

        # 3. Global Pooling (Sum)
        batch_size = walk_feats.shape[0]
        h_graph = torch.zeros(batch_size, h.shape[1], device=h.device)
        h_graph.index_add_(0, batch_indices, h)
        
        # 4. Combine with Walk Features
        h_walk = self.walk_encoder(walk_feats)
        
        combined = torch.cat([h_graph, h_walk], dim=1)
        
        # 5. Classify
        out = self.classifier(combined)
        return out

# ==========================================
# 5. Training Utilities
# ==========================================

def create_batch(graphs, walk_vectors, device):
    """
    Creates a batch of data in a format suitable for the manual GNN.
    Returns: Sparse Block Diagonal Adj, Flattened Features, Batch Indices, Walk Features, Labels
    """
    # Build Block Diagonal Adjacency
    node_feats_list = []
    batch_indices_list = []
    
    # Sparse matrix construction helpers
    rows = []
    cols = []
    node_offset = 0
    
    for i, G in enumerate(graphs):
        num_nodes = G.number_of_nodes()
        
        # Features (Handle missing features by assigning 0)
        feats = G.graph.get('node_feats', [])
        # If no node labels exist, use dummy label 0
        if not feats or len(feats) != num_nodes:
            feats = [0] * num_nodes
        node_feats_list.extend(feats)
        
        # Batch Indices
        batch_indices_list.extend([i] * num_nodes)
        
        # Edges
        es = np.array(G.edges())
        if len(es) > 0:
            # Undirected
            u, v = es[:, 0], es[:, 1]
            # Add self loops
            rows.extend(u + node_offset)
            cols.extend(v + node_offset)
            rows.extend(v + node_offset)
            cols.extend(u + node_offset)
        
        # Self loops
        all_nodes = np.arange(num_nodes) + node_offset
        rows.extend(all_nodes)
        cols.extend(all_nodes)
            
        node_offset += num_nodes

    # Create Tensors
    if len(rows) > 0:
        indices = torch.LongTensor([rows, cols])
        values = torch.ones(len(rows))
    else:
        # Handle case with no edges
        indices = torch.LongTensor([[], []])
        values = torch.FloatTensor([])

    size = (node_offset, node_offset)
    adj = torch.sparse_coo_tensor(indices, values, size).to(device)
    
    node_feats = torch.LongTensor(node_feats_list).to(device)
    batch_indices = torch.LongTensor(batch_indices_list).to(device)
    batch_walks = torch.tensor(walk_vectors, dtype=torch.float32).to(device)
    batch_labels = torch.tensor([g.graph['label'] for g in graphs], dtype=torch.long).to(device)
    
    return adj, node_feats, batch_walks, batch_indices, batch_labels

def train_eval_fold(train_idx, test_idx, graphs, walk_vectors, num_node_classes, num_graph_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize Model
    model = HybridGNN(
        input_dim=num_node_classes,
        walk_feat_dim=CONFIG["TOP_K_WALKS"],
        hidden_dim=CONFIG["HIDDEN_DIM"],
        output_dim=num_graph_classes,
        num_layers=CONFIG["GNN_LAYERS"]
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LEARNING_RATE"])
    criterion = nn.CrossEntropyLoss()
    
    # Training Loop
    # Shuffle training data
    train_graphs = [graphs[i] for i in train_idx]
    train_walks = walk_vectors[train_idx]
    n_train = len(train_idx)
    
    for epoch in range(CONFIG["EPOCHS"]):
        model.train()
        perm = np.random.permutation(n_train)
        
        for i in range(0, n_train, CONFIG["BATCH_SIZE"]):
            indices = perm[i : i + CONFIG["BATCH_SIZE"]]
            
            # Subset lists
            subset_graphs = [train_graphs[j] for j in indices]
            subset_walks = train_walks[indices]
            
            adj, nf, wf, bi, lbl = create_batch(subset_graphs, subset_walks, device)
            
            optimizer.zero_grad()
            output = model(adj, nf, wf, bi)
            loss = criterion(output, lbl)
            loss.backward()
            optimizer.step()

    # Evaluation
    model.eval()
    test_graphs = [graphs[i] for i in test_idx]
    test_walks = walk_vectors[test_idx]
    
    with torch.no_grad():
        # Process test set in one batch (or smaller chunks if OOM, but usually test sets are small enough)
        adj, nf, wf, bi, lbl = create_batch(test_graphs, test_walks, device)
        output = model(adj, nf, wf, bi)
        preds = output.argmax(dim=1).cpu().numpy()
        truth = lbl.cpu().numpy()
        acc = accuracy_score(truth, preds)
        
    return acc

# ==========================================
# 6. Main Execution
# ==========================================

def run_experiment():
    dataset_list = ["MUTAG", "NCI1", "PROTEINS", "PTC_MR", "NCI109"]
    
    results = []
    
    for ds_name in dataset_list:
        try:
            print(f"\n{'='*40}\nProcessing {ds_name}\n{'='*40}")
            
            # 1. Load Data
            graphs, labels, num_node_feats = load_tu_dataset(ds_name)
            
            # Remap Graph Labels to 0..K-1
            unique_labels = np.unique(labels)
            label_map = {l: i for i, l in enumerate(unique_labels)}
            for G in graphs:
                G.graph['label'] = label_map[G.graph['label']]
            
            num_classes = len(unique_labels)
            
            # 2. Precompute Anonymous Walk Features
            walk_engine = AnonymousWalkEngine(CONFIG["WALK_LENGTH"], CONFIG["NUM_WALKS"], CONFIG["TOP_K_WALKS"])
            walk_engine.precompute_vocabulary(graphs)
            
            print("   Generating walk feature vectors...")
            walk_vectors = np.array([walk_engine.get_graph_features(G) for G in graphs])
            
            # 3. 10-Fold CV
            kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
            accuracies = []
            
            # Use original labels array for splitting
            y_all = np.array([g.graph['label'] for g in graphs])
            indices = np.arange(len(graphs))
            
            print(f"   Starting 10-Fold CV on {len(graphs)} graphs...")
            for fold, (train_idx, test_idx) in enumerate(kf.split(indices, y_all)):
                acc = train_eval_fold(train_idx, test_idx, graphs, walk_vectors, num_node_feats, num_classes)
                accuracies.append(acc)
                # print(f"     Fold {fold+1}: {acc*100:.2f}%") # Optional verbose
                
            mean_acc = np.mean(accuracies) * 100
            std_acc = np.std(accuracies) * 100
            
            print(f"   >> Final Accuracy: {mean_acc:.2f}% (+/- {std_acc:.2f})")
            results.append({"Dataset": ds_name, "Accuracy": mean_acc, "Std": std_acc})
            
        except FileNotFoundError:
            print(f"Skipping {ds_name} (Files not found)")
        except Exception as e:
            print(f"Error on {ds_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save
    if results:
        df = pd.DataFrame(results)
        df.to_csv("Enhanced_GraphCSC_Results.csv", index=False)
        print("\nResults saved to Enhanced_GraphCSC_Results.csv")
        print(df)

if __name__ == "__main__":
    # Reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    run_experiment()