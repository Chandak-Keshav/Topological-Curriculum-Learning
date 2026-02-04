import os
import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from collections import defaultdict, Counter
from tqdm import tqdm
from itertools import combinations
from multiprocessing import Pool, cpu_count
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# ==========================================
# 1. Configuration & Hyperparameters (Optimized for Speed)
# ==========================================

CONFIG = {
    "WALK_LENGTH": 10,                  # l: number of steps in random walk
    "NUM_WALKS_PER_NODE": 10,           # T: reduced walks per node for speed
    "MAX_SUB_SIZE": 3,                  # Reduced max size (from 5 to 3) for ~30x fewer enumerations
    "PV_EPOCHS": 20,                    # Reduced epochs for PV-DBOW
    "PV_INFER_EPOCHS": 5,               # Reduced inference epochs
    "PV_LR": 0.025,                     # Learning rate for PV-DBOW (SGD)
    "K_NEG": 5,                         # Number of negative samples
    "N_FOLDS": 5,                       # Reduced to 5-fold CV for half the runtime
    "N_WORKERS": min(8, cpu_count()),   # Parallel workers for subgraph mining (Ryzen 5: 6-12 cores)
}

DATASET_PARAMS = {
    "MUTAG": {"theta": 0.15, "dim": 128},
    "NCI1": {"theta": 0.25, "dim": 16},     # Higher theta for fewer subgraphs on large datasets
    "PROTEINS": {"theta": 0.60, "dim": 32},
    "PTC_MR": {"theta": 0.75, "dim": 128},
    "NCI109": {"theta": 0.25, "dim": 16},   # Higher theta for NCI109
}

# ==========================================
# 2. Data Loader (Unchanged, but ensures 'feat' for WL)
# ==========================================

def load_tu_dataset(dataset_name, root_dir="dataset"):
    """
    Loads TUDataset (e.g., NCI1) from local folder.
    Updated to set 'feat' node attributes for WL hashing.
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
        
        # Set node attributes for relabeled graph
        num_nodes = G_rel.number_of_nodes()
        if feats:
            feat_dict = {i: feats[i] for i in range(num_nodes)}
            nx.set_node_attributes(G_rel, feat_dict, 'feat')
        else:
            # For unlabeled: use degree as initial label
            degs = [G_rel.degree(i) for i in range(num_nodes)]
            nx.set_node_attributes(G_rel, {i: degs[i] for i in range(num_nodes)}, 'feat')
        
        processed.append(G_rel)

    return processed, graph_labels, max_node_label + 1

# ==========================================
# 3. Anonymous Walks for Skeleton Features (Reduced Sampling)
# ==========================================

class AnonymousWalks:
    """
    Mines unique anonymous walk patterns for skeleton features (binary presence).
    """
    def __init__(self, walk_length, num_walks_per_node):
        self.walk_length = walk_length  # number of steps
        self.num_walks_per_node = num_walks_per_node
        self.vocab = []
        self.pat_to_idx = {}

    def get_anonymous_pattern(self, walk):
        mapping = {}
        cnt = 1
        pattern = []
        for node in walk:
            if node not in mapping:
                mapping[node] = cnt
                cnt += 1
            pattern.append(mapping[node])
        return tuple(pattern)

    def sample_walk(self, G, start):
        walk = [start]
        curr = start
        for _ in range(self.walk_length):
            neighbors = list(G.neighbors(curr))
            if not neighbors:
                break
            curr = np.random.choice(neighbors)
            walk.append(curr)
        return walk

    def mine_vocab(self, graphs):
        print("   Mining anonymous walk vocabulary on train graphs...")
        all_patterns = set()
        for G in tqdm(graphs):
            nodes = list(G.nodes())
            if not nodes:
                continue
            for start in nodes:
                for _ in range(self.num_walks_per_node):
                    walk = self.sample_walk(G, start)
                    if len(walk) == self.walk_length + 1:
                        pat = self.get_anonymous_pattern(walk)
                        all_patterns.add(pat)
        self.vocab = list(all_patterns)
        self.pat_to_idx = {pat: idx for idx, pat in enumerate(self.vocab)}
        print(f"   Vocabulary size: {len(self.vocab)} unique patterns.")
        return len(self.vocab)

    def get_skeleton_features(self, G):
        patterns = set()
        nodes = list(G.nodes())
        if not nodes:
            return np.zeros(len(self.vocab))
        for start in nodes:
            for _ in range(self.num_walks_per_node):
                walk = self.sample_walk(G, start)
                if len(walk) == self.walk_length + 1:
                    pat = self.get_anonymous_pattern(walk)
                    if pat in self.pat_to_idx:
                        patterns.add(pat)
        vec = np.zeros(len(self.vocab))
        for pat in patterns:
            vec[self.pat_to_idx[pat]] = 1.0
        return vec

# ==========================================
# 4. Frequent Subgraph Mining for Component Features (Parallelized)
# ==========================================

def compute_graph_hashes(G, max_size):
    """
    Computes WL hashes of all connected induced subgraphs up to max_size.
    Uses 'feat' if available, else degree.
    No relabeling needed for WL invariance.
    """
    hashes = set()
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return hashes
    
    # Determine node_attr
    if 'feat' in G.nodes[nodes[0]]:
        node_attr = 'feat'
    else:
        # Temporary degree labels
        for node in nodes:
            G.nodes[node]['temp_label'] = G.degree(node)
        node_attr = 'temp_label'
    
    for sz in range(1, min(max_size + 1, n + 1)):
        for comb in combinations(nodes, sz):
            sub_nodes = comb  # tuple, sorted since combinations
            subG = G.subgraph(sub_nodes).copy()
            if nx.is_connected(subG):
                h = nx.weisfeiler_lehman_graph_hash(subG, node_attr=node_attr)
                hashes.add(h)
    
    # Clean temp labels if set
    if node_attr == 'temp_label':
        for node in nodes:
            if 'temp_label' in G.nodes[node]:
                del G.nodes[node]['temp_label']
    
    return hashes

def mine_frequent_subgraphs(graphs, theta, max_size):
    """
    Mines frequent subgraphs using subgraph enumeration and support counting.
    Parallelized over graphs.
    """
    print("   Computing subgraph hashes for train graphs (parallel)...")
    with Pool(CONFIG["N_WORKERS"]) as pool:
        graph_hashes = list(tqdm(pool.starmap(compute_graph_hashes, [(G, max_size) for G in graphs]), total=len(graphs)))
    
    all_possible_hashes = set()
    for gh in graph_hashes:
        all_possible_hashes.update(gh)
    print("   Computing supports...")
    frequent_hashes = [
        h for h in tqdm(all_possible_hashes)
        if sum(1 for gh in graph_hashes if h in gh) / len(graphs) >= theta
    ]
    print(f"   Found {len(frequent_hashes)} frequent subgraphs.")
    return frequent_hashes, graph_hashes

def get_component_features(graph_hashes_i, frequent_hashes):
    """
    Binary presence vector for frequent subgraphs.
    """
    vec = np.zeros(len(frequent_hashes))
    for j, h in enumerate(frequent_hashes):
        if h in graph_hashes_i:
            vec[j] = 1.0
    return vec

# ==========================================
# 5. PV-DBOW Model (Reduced Epochs)
# ==========================================

class PVDBOW(nn.Module):
    """
    Paragraph Vector - Distributed Bag of Words (DBOW) for graph embeddings.
    """
    def __init__(self, num_docs, vocab_size, dim):
        super(PVDBOW, self).__init__()
        self.doc_emb = nn.Embedding(num_docs, dim)
        self.word_emb = nn.Embedding(vocab_size, dim)
        self.doc_emb.weight.data.normal_(0, 0.01 / dim)
        self.word_emb.weight.data.normal_(0, 0.01 / dim)

def train_pvdbow(model, words_per_doc, epochs, lr, k_neg, device):
    """
    Trains PV-DBOW using negative sampling.
    Updated: one update per doc, sum pos_loss over words, shared negs.
    """
    optimizer = optim.SGD(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        num_docs = 0
        pbar = tqdm(words_per_doc, desc=f"Epoch {epoch+1}/{epochs}")
        for doc_idx, words in enumerate(pbar):
            if len(words) == 0:
                continue
            doc_tensor = torch.tensor(doc_idx, device=device, dtype=torch.long)
            doc_emb = model.doc_emb(doc_tensor)
            doc_set = set(words)
            
            # Positive loss: sum over words
            pos_loss = 0.0
            for w in words:
                pos_idx = torch.tensor([w], device=device, dtype=torch.long)
                pos_emb = model.word_emb(pos_idx).squeeze(0)
                score_pos = torch.dot(doc_emb, pos_emb)
                pos_loss += -torch.log(torch.sigmoid(score_pos) + 1e-15)
            
            # Negative samples: K from absent
            negs = set()
            while len(negs) < k_neg:
                neg = np.random.randint(0, model.word_emb.num_embeddings)
                if neg not in doc_set:
                    negs.add(neg)
            neg_idxs = torch.tensor(list(negs), device=device, dtype=torch.long)
            neg_embs = model.word_emb(neg_idxs)
            scores_neg = torch.matmul(doc_emb.unsqueeze(0), neg_embs.t()).squeeze(0)
            neg_loss = -torch.sum(torch.log(torch.sigmoid(-scores_neg) + 1e-15))
            
            loss = pos_loss + neg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_docs += 1
        if num_docs > 0:
            avg_loss = total_loss / num_docs
            pbar.set_postfix({"Avg Loss": f"{avg_loss:.4f}"})

def infer_doc_emb(model, words, dim, lr, infer_epochs, k_neg, device):
    """
    Infers embedding for a new document (test graph) by optimizing its PV.
    """
    if len(words) == 0:
        return torch.zeros(dim, device=device)
    model.word_emb.requires_grad_(False)
    doc_emb = nn.Parameter(torch.zeros(dim, device=device))
    optimizer = optim.SGD([doc_emb], lr=lr)
    doc_set = set(words)
    for _ in range(infer_epochs):
        # Similar to train: sum pos + neg
        pos_loss = 0.0
        for w in words:
            pos_idx = torch.tensor([w], device=device, dtype=torch.long)
            pos_emb = model.word_emb(pos_idx).squeeze(0)
            score_pos = torch.dot(doc_emb, pos_emb)
            pos_loss += -torch.log(torch.sigmoid(score_pos) + 1e-15)
        
        negs = set()
        while len(negs) < k_neg:
            neg = np.random.randint(0, model.word_emb.num_embeddings)
            if neg not in doc_set:
                negs.add(neg)
        neg_idxs = torch.tensor(list(negs), device=device, dtype=torch.long)
        neg_embs = model.word_emb(neg_idxs)
        scores_neg = torch.matmul(doc_emb.unsqueeze(0), neg_embs.t()).squeeze(0)
        neg_loss = -torch.sum(torch.log(torch.sigmoid(-scores_neg) + 1e-15))
        
        loss = pos_loss + neg_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.word_emb.requires_grad_(True)
    return doc_emb.detach()

# ==========================================
# 6. Training/Evaluation Fold (Parallel Test Hashes)
# ==========================================

def train_eval_fold(train_idx, test_idx, graphs, labels, theta, dim):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_graphs = [graphs[i] for i in train_idx]
    test_graphs = [graphs[i] for i in test_idx]
    y_train = labels[train_idx]
    y_test = labels[test_idx]
    
    # Skeleton: Anonymous Walks
    aw = AnonymousWalks(CONFIG["WALK_LENGTH"], CONFIG["NUM_WALKS_PER_NODE"])
    mu = aw.mine_vocab(train_graphs)
    skeleton_train = np.array([aw.get_skeleton_features(G) for G in train_graphs])
    skeleton_test = np.array([aw.get_skeleton_features(G) for G in test_graphs])
    
    # Components: Frequent Subgraphs (parallel)
    frequent_hashes, train_graph_hashes = mine_frequent_subgraphs(
        train_graphs, theta, CONFIG["MAX_SUB_SIZE"]
    )
    nu = len(frequent_hashes)
    
    component_train = np.array([
        get_component_features(train_graph_hashes[i], frequent_hashes) for i in range(len(train_graphs))
    ])
    
    # Parallel for test hashes
    print("   Computing subgraph hashes for test graphs (parallel)...")
    with Pool(CONFIG["N_WORKERS"]) as pool:
        test_graph_hashes = list(tqdm(pool.starmap(compute_graph_hashes, [(G, CONFIG["MAX_SUB_SIZE"]) for G in test_graphs]), total=len(test_graphs)))
    
    component_test = np.array([
        get_component_features(test_graph_hashes[i], frequent_hashes) for i in range(len(test_graphs))
    ])
    
    # Prepare words for PV-DBOW (bag-of-words: skeleton + components)
    vocab_size = mu + nu
    words_train = []
    for i in range(len(train_graphs)):
        ws = [j for j in range(mu) if skeleton_train[i, j] == 1]
        ws += [mu + j for j in range(nu) if component_train[i, j] == 1]
        words_train.append(ws)
    
    words_test = []
    for i in range(len(test_graphs)):
        ws = [j for j in range(mu) if skeleton_test[i, j] == 1]
        ws += [mu + j for j in range(nu) if component_test[i, j] == 1]
        words_test.append(ws)
    
    # Train PV-DBOW on train
    model = PVDBOW(len(train_graphs), vocab_size, dim).to(device)
    train_pvdbow(model, words_train, CONFIG["PV_EPOCHS"], CONFIG["PV_LR"], CONFIG["K_NEG"], device)
    X_train = model.doc_emb.weight.detach().cpu().numpy()
    
    # Infer embeddings for test
    X_test = np.zeros((len(test_graphs), dim))
    for i, ws in enumerate(words_test):
        emb = infer_doc_emb(
            model, ws, dim, CONFIG["PV_LR"], CONFIG["PV_INFER_EPOCHS"],
            CONFIG["K_NEG"], device
        )
        X_test[i] = emb.cpu().numpy()
    
    # Classification with SVM (RBF kernel as in paper)
    clf = SVC(kernel='rbf', gamma='scale')
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    
    return acc

# ==========================================
# 7. Main Execution (5-Fold CV)
# ==========================================

def run_experiment():
    dataset_list = ["MUTAG", "NCI1", "PROTEINS", "PTC_MR", "NCI109"]
    
    results = []
    
    for ds_name in dataset_list:
        try:
            print(f"\n{'='*40}\nProcessing {ds_name}\n{'='*40}")
            
            # 1. Load Data
            graphs, raw_labels, _ = load_tu_dataset(ds_name)
            
            # Remap Graph Labels to 0..K-1
            unique_labels = np.unique(raw_labels)
            label_map = {l: i for i, l in enumerate(unique_labels)}
            labels = np.array([label_map[l] for l in raw_labels])
            for G in graphs:
                G.graph['label'] = label_map[G.graph['label']]
            
            num_classes = len(unique_labels)
            
            # Dataset-specific params
            params = DATASET_PARAMS.get(ds_name, {"theta": 0.2, "dim": 64})
            theta = params["theta"]
            dim = params["dim"]
            
            # 2. 5-Fold CV (reduced from 10)
            kf = StratifiedKFold(n_splits=CONFIG["N_FOLDS"], shuffle=True, random_state=42)
            accuracies = []
            
            indices = np.arange(len(graphs))
            y_all = labels
            
            print(f"   Starting {CONFIG['N_FOLDS']}-Fold CV on {len(graphs)} graphs...")
            for fold, (train_idx, test_idx) in enumerate(kf.split(indices, y_all)):
                acc = train_eval_fold(train_idx, test_idx, graphs, labels, theta, dim)
                accuracies.append(acc)
                print(f"     Fold {fold+1}: {acc*100:.2f}%")
                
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
        df.to_csv("GraphCSC_Results_Fast_prot.csv", index=False)
        print("\nResults saved to GraphCSC_Results_Fast.csv")
        print(df)

if __name__ == "__main__":
    # Reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    run_experiment()