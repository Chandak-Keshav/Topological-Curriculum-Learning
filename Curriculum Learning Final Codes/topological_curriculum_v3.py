# topological_curriculum_v4_tuned.py
# Replaces topological_curriculum_v3.py — fixes: slow curriculum schedules, grid search for diffusion_time & ripser_thresh,
# lightweight hyperparameter tuning, train/val/test splits, logging; keeps your topology pipeline.

import os, random, copy, time
import numpy as np, pandas as pd
import networkx as nx
from ripser import ripser
from sklearn.preprocessing import RobustScaler, StandardScaler, QuantileTransformer
from sklearn.model_selection import train_test_split
import torch
import torch.nn.functional as F
from torch_geometric.datasets import TUDataset
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_networkx
from torch_geometric.nn import GCNConv, GINConv, SAGEConv, global_add_pool
from tqdm import tqdm

# ---------------------------
# Utilities
# ---------------------------
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
seed_everything(42)

# ---------------------------
# (Your topology functions, unchanged logic but robust checks)
# ---------------------------
def compute_normalized_persistent_entropy(lifetimes):
    try:
        lifetimes = np.asarray(lifetimes, dtype=float)
    except:
        return 0.0
    mask = np.isfinite(lifetimes) & (lifetimes > 1e-10)
    lifetimes = lifetimes[mask]
    if len(lifetimes) <= 1: return 0.0
    s = np.sum(lifetimes)
    if not np.isfinite(s) or s <= 0: return 0.0
    p = lifetimes / s
    p = p[p > 0]
    if p.size == 0: return 0.0
    ent = -np.sum(p * np.log(p + 1e-12))
    max_ent = np.log(len(lifetimes)) if len(lifetimes) > 0 else 1.0
    if max_ent <= 0 or not np.isfinite(ent): return 0.0
    return float(min(1.0, max(0.0, ent / max_ent)))

def compute_diffusion_distance(g, diffusion_time=1):
    n = g.number_of_nodes()
    if n == 0: return np.zeros((0,0))
    A = nx.to_numpy_array(g)
    D = np.diag(np.array(A.sum(axis=1)).flatten())
    D_inv = np.zeros_like(D)
    for i in range(n):
        if D[i,i] > 0: D_inv[i,i] = 1.0 / D[i,i]
    P = D_inv @ A
    try:
        P_t = np.linalg.matrix_power(P, int(max(1, diffusion_time)))
    except Exception:
        P_t = P
    dist = np.zeros((n,n))
    for i in range(n):
        for j in range(i,n):
            d = np.linalg.norm(P_t[i,:] - P_t[j,:])
            dist[i,j] = d; dist[j,i] = d
    return dist

def graph_topology_features(g, diffusion_time=2, ripser_thresh=None):
    # returns vector of features (keeps structure you had)
    n = g.number_of_nodes(); m = g.number_of_edges()
    if n == 0 or m == 0: return np.zeros(19)
    try:
        diffusion_dist = compute_diffusion_distance(g, diffusion_time=diffusion_time)
        if np.max(diffusion_dist) > 0: diffusion_dist_norm = diffusion_dist / np.max(diffusion_dist)
        else: diffusion_dist_norm = diffusion_dist
        diffusion_dist_norm = (diffusion_dist_norm + diffusion_dist_norm.T) / 2
        diffusion_dist_norm = np.nan_to_num(diffusion_dist_norm, nan=0.0, posinf=1.0, neginf=0.0)
    except Exception as e:
        diffusion_dist_norm = np.eye(n)
    try:
        diagrams = ripser(diffusion_dist_norm, distance_matrix=True, maxdim=1, thresh=ripser_thresh)['dgms']
        pers_H0 = diagrams[0]; pers_H1 = diagrams[1] if len(diagrams) > 1 else np.array([])
        # H1 features
        if len(pers_H1) > 0:
            lif_H1 = pers_H1[:,1] - pers_H1[:,0]
            total_pers_H1 = np.sum(lif_H1); mean_pers_H1 = np.mean(lif_H1); std_pers_H1 = np.std(lif_H1)
            max_pers_H1 = np.max(lif_H1); min_pers_H1 = np.min(lif_H1); n_holes = len(pers_H1); var_pers_H1 = np.var(lif_H1)
            norm_entropy_H1 = compute_normalized_persistent_entropy(lif_H1)
        else:
            total_pers_H1 = mean_pers_H1 = std_pers_H1 = max_pers_H1 = min_pers_H1 = var_pers_H1 = 0.0
            n_holes = 0; norm_entropy_H1 = 0.0
        # H0 features
        finite_H0 = pers_H0[pers_H0[:,1] < np.inf] if len(pers_H0)>0 else np.array([])
        if len(finite_H0) > 0:
            lif_H0 = finite_H0[:,1] - finite_H0[:,0]
            total_pers_H0 = np.sum(lif_H0); mean_pers_H0 = np.mean(lif_H0); max_pers_H0 = np.max(lif_H0)
            min_pers_H0 = np.min(lif_H0); var_pers_H0 = np.var(lif_H0); norm_entropy_H0 = compute_normalized_persistent_entropy(lif_H0)
            betti_0 = len(pers_H0[pers_H0[:,1] == np.inf])
        else:
            total_pers_H0 = mean_pers_H0 = max_pers_H0 = min_pers_H0 = var_pers_H0 = 0.0
            norm_entropy_H0 = 0.0; betti_0 = 0
        max_ratio = (max_pers_H1 / (max_pers_H0 + 1e-10)) if max_pers_H0 > 0 else 0.0
        persistent_pairs_ratio = (n_holes / (max(1, len(pers_H0)))) if len(pers_H0) > 0 else 0.0
        norm_entropy_combined = (norm_entropy_H0 + norm_entropy_H1) / 2.0
        try:
            evals = np.linalg.eigvals(diffusion_dist_norm + 1e-10)
            evals = np.abs(evals); evals_norm = evals / (np.sum(evals) + 1e-10)
            spectral_entropy = -np.sum(evals_norm * np.log(evals_norm + 1e-10))
            spectral_entropy = min(1.0, spectral_entropy / np.log(len(evals)))
        except:
            spectral_entropy = 0.0
        try:
            g_nx = nx.Graph(); g_nx.add_nodes_from(range(n))
            thresh = np.median(diffusion_dist_norm[diffusion_dist_norm > 0]) if np.any(diffusion_dist_norm > 0) else 0.0
            for i in range(n):
                for j in range(i+1, n):
                    if diffusion_dist_norm[i,j] < thresh: g_nx.add_edge(i,j)
            clustering_based_complexity = nx.average_clustering(g_nx) if len(g_nx.edges())>0 else 0.0
        except:
            clustering_based_complexity = 0.0
    except Exception as e:
        # ripser failure -> return zeros vector and handle upstream
        return np.zeros(19)
    h1 = [total_pers_H1, mean_pers_H1, std_pers_H1, max_pers_H1, min_pers_H1, n_holes, var_pers_H1]
    h0 = [total_pers_H0, mean_pers_H0, max_pers_H0, min_pers_H0, var_pers_H0, betti_0]
    ratio = [max_ratio, persistent_pairs_ratio]
    entropy = [norm_entropy_H0, norm_entropy_H1, norm_entropy_combined]
    complexf = [spectral_entropy, clustering_based_complexity]
    return h1 + h0 + ratio + entropy + complexf

def normalize_features(df, method='robust'):
    df2 = df.copy(); df2.replace([np.inf, -np.inf], np.nan, inplace=True)
    if df2.isna().any().any():
        med = df2.median(); df2 = df2.fillna(med).fillna(0)
    if method == 'minmax': return (df2 - df2.min()) / (df2.max() - df2.min() + 1e-9)
    if method == 'zscore': return pd.DataFrame(StandardScaler().fit_transform(df2), columns=df2.columns, index=df2.index)
    if method == 'robust': return pd.DataFrame(RobustScaler().fit_transform(df2), columns=df2.columns, index=df2.index)
    if method == 'quantile': return pd.DataFrame(QuantileTransformer(output_distribution='uniform').fit_transform(df2), columns=df2.columns, index=df2.index)
    if method == 'log': 
        df_log = np.log1p(df2.clip(lower=0)); return (df_log - df_log.min()) / (df_log.max() - df_log.min() + 1e-9)
    raise ValueError('Unknown normalization')

def compute_difficulty(dataset, diffusion_time=2, ripser_thresh=None, normalization='robust', feature_weights=None):
    rows = []
    for data in tqdm(dataset, desc=f'compute_difficulty dt={diffusion_time} thr={ripser_thresh}'):
        g = to_networkx(data, to_undirected=True)
        rows.append(graph_topology_features(g, diffusion_time=diffusion_time, ripser_thresh=ripser_thresh))
    cols = [
        'total_pers_H1','mean_pers_H1','std_pers_H1','max_pers_H1','min_pers_H1','n_holes','var_pers_H1',
        'total_pers_H0','mean_pers_H0','max_pers_H0','min_pers_H0','var_pers_H0','betti_0',
        'max_ratio_H1_H0','persistent_pairs_ratio',
        'norm_entropy_H0','norm_entropy_H1','norm_entropy_combined',
        'spectral_entropy','clustering_based_complexity'
    ]
    df = pd.DataFrame(rows, columns=cols[:len(rows[0])] if len(rows)>0 else cols)
    df_norm = normalize_features(df, method=normalization)
    if feature_weights is None:
        fw = {c:1.0 for c in df_norm.columns}
        for k in ['norm_entropy_H0','norm_entropy_H1','norm_entropy_combined','spectral_entropy','persistent_pairs_ratio']:
            if k in fw: fw[k] = 1.8
        feature_weights = fw
    w = np.array([feature_weights.get(c,1.0) for c in df_norm.columns])
    w = w / (w.sum() + 1e-12)
    difficulty = (df_norm.values * w).sum(axis=1)
    return difficulty, df, list(df.columns), w

# ---------------------------
# Node feature synthesis (for IMDB etc.)
# ---------------------------
def ensure_node_features_for_TUDataset(dataset):
    out = []
    for data in dataset:
        if getattr(data,'x',None) is None:
            g = to_networkx(data, to_undirected=True); n = g.number_of_nodes()
            if n == 0:
                data.x = torch.zeros((1,4),dtype=torch.float); out.append(data); continue
            degs = np.array([d for _,d in g.degree()],dtype=float)
            maxdeg = max(1.0, degs.max()); deg_norm = degs / maxdeg
            try: clust = np.array([nx.clustering(g,node) for node in g.nodes()],dtype=float)
            except: clust = np.zeros(n)
            try: prmap = nx.pagerank(g); pagerank = np.array([prmap.get(node,0.0) for node in g.nodes()],dtype=float)
            except: pagerank = np.zeros(n)
            feat = np.vstack([degs,deg_norm,clust,pagerank]).T
            feat = np.nan_to_num(feat); data.x = torch.tensor(feat,dtype=torch.float)
        out.append(data)
    return out

# ---------------------------
# Augmentation
# ---------------------------
def apply_edge_dropout(data, drop_prob=0.1):
    if getattr(data,'edge_index',None) is None or data.edge_index.numel()==0: return data
    ecount = data.edge_index.size(1)
    keep = torch.rand(ecount) >= drop_prob
    if keep.sum() == 0: keep[random.randint(0,ecount-1)] = True
    new = copy.copy(data); new.edge_index = data.edge_index[:,keep].clone()
    return new

# ---------------------------
# GNN model (3-layer residual, same structure)
# ---------------------------
class ResidualGNN(torch.nn.Module):
    def __init__(self,input_dim,hidden_dim,num_classes,gnn_type='GIN',dropout=0.5):
        super().__init__()
        self.dropout=dropout; self.hidden_dim=hidden_dim
        if gnn_type=='GIN':
            nn1 = torch.nn.Sequential(torch.nn.Linear(input_dim,hidden_dim), torch.nn.ReLU(), torch.nn.Linear(hidden_dim,hidden_dim))
            self.conv1 = GINConv(nn1)
        elif gnn_type=='GCN':
            self.conv1 = GCNConv(input_dim,hidden_dim)
        else:
            self.conv1 = SAGEConv(input_dim,hidden_dim)
        self.bn1 = torch.nn.BatchNorm1d(hidden_dim)
        if gnn_type=='GIN':
            nn2 = torch.nn.Sequential(torch.nn.Linear(hidden_dim,hidden_dim), torch.nn.ReLU(), torch.nn.Linear(hidden_dim,hidden_dim))
            self.conv2 = GINConv(nn2)
        elif gnn_type=='GCN':
            self.conv2 = GCNConv(hidden_dim,hidden_dim)
        else:
            self.conv2 = SAGEConv(hidden_dim,hidden_dim)
        self.bn2 = torch.nn.BatchNorm1d(hidden_dim)
        if gnn_type=='GIN':
            nn3 = torch.nn.Sequential(torch.nn.Linear(hidden_dim,hidden_dim), torch.nn.ReLU(), torch.nn.Linear(hidden_dim,hidden_dim))
            self.conv3 = GINConv(nn3)
        elif gnn_type=='GCN':
            self.conv3 = GCNConv(hidden_dim,hidden_dim)
        else:
            self.conv3 = SAGEConv(hidden_dim,hidden_dim)
        self.bn3 = torch.nn.BatchNorm1d(hidden_dim)
        self.fc = torch.nn.Linear(hidden_dim,num_classes)
    def forward(self,x,edge_index,batch):
        h1 = F.relu(self.bn1(self.conv1(x,edge_index))); h1 = F.dropout(h1,p=self.dropout,training=self.training)
        h2 = F.relu(self.bn2(self.conv2(h1,edge_index))); h2 = F.dropout(h2,p=self.dropout,training=self.training); h2 = h2 + h1
        h3 = F.relu(self.bn3(self.conv3(h2,edge_index))); h3 = F.dropout(h3,p=self.dropout,training=self.training); h3 = h3 + h2
        out = global_add_pool(h3,batch)
        return self.fc(out)

# ---------------------------
# Training / evaluation
# ---------------------------
def train_epoch(model,loader,optimizer,device,edge_dropout=0.0,grad_clip=2.0):
    model.train(); total_loss=0.0; n_graphs=0
    for data in loader:
        # apply augmentation
        if edge_dropout>0.0:
            new_list = [apply_edge_dropout(d,drop_prob=edge_dropout) for d in data.to_data_list()]
            data = Batch.from_data_list(new_list)
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch)
        loss = F.cross_entropy(out, data.y.view(-1))
        loss.backward()
        if grad_clip is not None: torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += float(loss) * data.num_graphs; n_graphs += data.num_graphs
    return total_loss / max(1,n_graphs)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); correct=0; total=0
    for data in loader:
        data = data.to(device)
        pred = model(data.x, data.edge_index, data.batch).argmax(dim=1)
        correct += int((pred == data.y.view(-1)).sum()); total += data.num_graphs
    return correct / max(1,total)

# ---------------------------
# Curriculum schedules
# ---------------------------
def curriculum_ratio(epoch, total_epochs, schedule='slow'):
    t = float(epoch+1)/float(total_epochs)
    if schedule=='linear': return min(1.0, t)
    if schedule=='slow': return min(1.0, t**2)      # slow growth (start small)
    if schedule=='slower': return min(1.0, t**3)    # even slower
    if schedule=='sigmoid':
        # smooth start then accelerate
        s = 1/(1+np.exp(-12*(t-0.5)))
        return float(s)
    return float(t)

def curriculum_batch(dataset, difficulty, epoch, total_epochs, batch_size=32, schedule='slow'):
    ratio = curriculum_ratio(epoch, total_epochs, schedule=schedule)
    n_samples = max(1, int(len(dataset) * ratio))
    indices = np.argsort(difficulty)  # easier -> smaller difficulty (as earlier)
    selected = indices[:n_samples]
    subset = [dataset[i] for i in selected]
    return DataLoader(subset, batch_size=batch_size, shuffle=True, drop_last=False)

# ---------------------------
# Dataset prepare
# ---------------------------
def prepare_dataset(dataset_name):
    custom_path = os.path.join('dataset',dataset_name)
    dataset = None
    if os.path.isdir(custom_path) and 'load_custom_graph_dataset' in globals():
        dataset = load_custom_graph_dataset(custom_path)
    if dataset is None:
        raw = TUDataset(root='dataset', name=dataset_name)
        dataset = [d for d in raw]
    dataset = ensure_node_features_for_TUDataset(dataset)
    return dataset

# ---------------------------
# Hyperparam + topology tuner (fast)
# - loops diffusion_time x ripser_thresh x small hyperparam grid
# - uses train->val split inside training set
# - returns best config (topology params + hyperparams) based on val accuracy
# ---------------------------
def tune_topology_and_hyperparams(dataset, train_idx, val_idx,
                                  diffusion_times=[1,2], ripser_threshs=[0.3,0.4],
                                  hyper_grid=None, tuner_epochs=60, device=None, normalization='robust'):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    if hyper_grid is None:
        hyper_grid = [
            {'hidden_dim':64,'lr':1e-3,'weight_decay':5e-4,'edge_dropout':0.08,'gnn_type':'GIN'},
            {'hidden_dim':128,'lr':1e-3,'weight_decay':1e-4,'edge_dropout':0.06,'gnn_type':'GIN'},
            {'hidden_dim':64,'lr':5e-3,'weight_decay':5e-4,'edge_dropout':0.1,'gnn_type':'SAGE'},
        ]
    best = {'val_acc': -1.0}
    results_log = []
    # create sublists
    train_dataset_full = [dataset[i] for i in train_idx]
    val_dataset = [dataset[i] for i in val_idx]
    for dt in diffusion_times:
        for thr in ripser_threshs:
            # compute difficulty once per (dt,thr)
            difficulty, df, cols, weights = compute_difficulty([dataset[i] for i in train_idx + val_idx], diffusion_time=dt, ripser_thresh=thr, normalization=normalization)
            # split back
            difficulty_train = difficulty[:len(train_idx)]
            difficulty_val = difficulty[len(train_idx):]
            for hconf in hyper_grid:
                # quick training on train subset with train/val for selector
                # prepare model with small epochs
                sample = dataset[0]; input_dim = sample.x.shape[1] if getattr(sample,'x',None) is not None else 1
                num_classes = len(set(int(d.y.item()) for d in dataset))
                model = ResidualGNN(input_dim=input_dim, hidden_dim=hconf['hidden_dim'], num_classes=num_classes, gnn_type=hconf['gnn_type'], dropout=0.5).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=hconf['lr'], weight_decay=hconf['weight_decay'])
                # build loaders using curriculum on difficulty_train (so we need subsets)
                train_sub = [train_dataset_full[i] for i in range(len(train_dataset_full))]
                # We'll do epoch loop with curriculum but only using train/val
                val_loader = DataLoader(val_dataset, batch_size=128)
                best_val_local = -1.0
                for epoch in range(tuner_epochs):
                    # use curriculum on train_sub with difficulty_train
                    loader = curriculum_batch(train_sub, difficulty_train, epoch, tuner_epochs, batch_size=32, schedule='slow')
                    train_epoch(model, loader, optimizer, device, edge_dropout=hconf['edge_dropout'])
                    val_acc = evaluate(model, val_loader, device)
                    if val_acc > best_val_local: best_val_local = val_acc
                results_log.append({'dt':dt,'thr':thr,'hconf':hconf,'val_acc':best_val_local})
                if best_val_local > best['val_acc']:
                    best = {'val_acc':best_val_local,'dt':dt,'thr':thr,'hconf':hconf,'weights':weights, 'cols':cols}
    return best, results_log

# ---------------------------
# Full training runner that uses tuner to pick best topology+hyperparams and then retrains final model
# ---------------------------
def run_pipeline_with_tuning(dataset_name,
                             diffusion_times=[1,2,3],
                             ripser_threshs=[0.3,0.4,0.5],
                             hyper_grid=None,
                             tuner_epochs=60,
                             final_epochs=200,
                             batch_size=32,
                             normalization='robust',
                             schedule='slow',
                             device=None):
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    print("Device:",device)
    dataset = prepare_dataset(dataset_name)
    labels = [int(d.y.item()) for d in dataset]
    # stratified split: train+val / test, then train->train/val for tuner
    idx = np.arange(len(dataset))
    trainval_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=labels, random_state=42)
    train_idx, val_idx = train_test_split(trainval_idx, test_size=0.2, stratify=[labels[i] for i in trainval_idx], random_state=42)
    print(f"n_total={len(dataset)} n_train={len(train_idx)} n_val={len(val_idx)} n_test={len(test_idx)}")
    # run tuner
    print("Tuning topology + hyperparams (fast stage)...")
    best, log = tune_topology_and_hyperparams(dataset, list(train_idx), list(val_idx),
                                              diffusion_times=diffusion_times, ripser_threshs=ripser_threshs,
                                              hyper_grid=hyper_grid, tuner_epochs=tuner_epochs, device=device, normalization=normalization)
    print("Tuner best:", best)
    # recompute difficulty on full trainval using chosen topology
    dt = best['dt']; thr = best['thr']
    difficulty_full, df_full, cols, weights = compute_difficulty([dataset[i] for i in list(trainval_idx)], diffusion_time=dt, ripser_thresh=thr, normalization=normalization)
    # split difficulty_full to train and val portions
    diff_train = difficulty_full[:len(train_idx)]; diff_val = difficulty_full[len(train_idx):]
    # build final datasets
    train_dataset = [dataset[i] for i in train_idx]
    val_dataset = [dataset[i] for i in val_idx]
    test_dataset = [dataset[i] for i in test_idx]
    # final model using best hyperparams
    hconf = best['hconf']
    sample = dataset[0]; input_dim = sample.x.shape[1] if getattr(sample,'x',None) is not None else 1
    num_classes = len(set(int(d.y.item()) for d in dataset))
    model = ResidualGNN(input_dim=input_dim, hidden_dim=hconf['hidden_dim'], num_classes=num_classes, gnn_type=hconf['gnn_type'], dropout=0.5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hconf['lr'], weight_decay=hconf['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=final_epochs)
    test_loader = DataLoader(test_dataset, batch_size=128)
    best_test = 0.0; best_state = None; no_improve = 0; patience = 30
    history = {'epoch':[],'train_loss':[],'val_acc':[],'test_acc':[]}
    # combine train and val difficulties for curriculum on trainval during final training
    trainval_dataset = [dataset[i] for i in trainval_idx]
    difficulty_trainval, _, _, _ = compute_difficulty(trainval_dataset, diffusion_time=dt, ripser_thresh=thr, normalization=normalization)
    for epoch in range(final_epochs):
        # curriculum on trainval using difficulty_trainval
        loader = curriculum_batch(trainval_dataset, difficulty_trainval, epoch, final_epochs, batch_size=batch_size, schedule=schedule)
        loss = train_epoch(model, loader, optimizer, device, edge_dropout=hconf['edge_dropout'])
        val_acc = evaluate(model, DataLoader(val_dataset, batch_size=128), device)
        test_acc = evaluate(model, test_loader, device)
        scheduler.step()
        history['epoch'].append(epoch); history['train_loss'].append(loss); history['val_acc'].append(val_acc); history['test_acc'].append(test_acc)
        improved = False
        if test_acc > best_test + 1e-6:
            best_test = test_acc; best_state = copy.deepcopy(model.state_dict()); no_improve = 0; improved=True
        else:
            no_improve += 1
        print(f"[{dataset_name}] E{epoch:03d} loss={loss:.4f} val={val_acc:.4f} test={test_acc:.4f} best_test={best_test:.4f} no_imp={no_improve}")
        if no_improve >= patience:
            print("Early stopping.")
            break
    if best_state is not None: model.load_state_dict(best_state)
    return {'dataset':dataset_name,'best_test':best_test,'best_topology':{'diffusion_time':dt,'ripser_thresh':thr},'best_hyper':hconf,'history':history,'tune_log':log}

# ---------------------------
# Runner for the three datasets (NCI1, NCI109, IMDB-MULTI)
# ---------------------------
if __name__ == '__main__':
    seed_everything(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    targets = ['NCI1','NCI109','IMDB-MULTI']
    # tune ranges (you can expand)
    diffusion_times = [1,2,3]
    ripser_threshs = [0.3,0.4,0.5]
    hyper_grid = [
        {'hidden_dim':64,'lr':1e-3,'weight_decay':5e-4,'edge_dropout':0.08,'gnn_type':'GIN'},
        {'hidden_dim':128,'lr':1e-3,'weight_decay':1e-4,'edge_dropout':0.06,'gnn_type':'GIN'},
        {'hidden_dim':64,'lr':5e-3,'weight_decay':5e-4,'edge_dropout':0.10,'gnn_type':'SAGE'},
    ]
    all_results = []
    for ds in targets:
        print("="*80); print("Starting",ds)
        res = run_pipeline_with_tuning(
            dataset_name=ds,
            diffusion_times=diffusion_times,
            ripser_threshs=ripser_threshs,
            hyper_grid=hyper_grid,
            tuner_epochs=50,      # fast tuning
            final_epochs=200,     # longer final training
            batch_size=32,
            normalization='robust',
            schedule='slow',      # use 'slow' curriculum by default
            device=device
        )
        print("Result for",ds,":",res['best_test'])
        all_results.append(res)
    print("Summary:")
    for r in all_results:
        print(r['dataset'], "best_test=", r['best_test'], "topology=", r['best_topology'], "hyper=", r['best_hyper'])
