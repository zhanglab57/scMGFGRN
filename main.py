#!/usr/bin/env python
# coding: utf-8

# In[101]:
from sklearn import metrics
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, auc, average_precision_score,precision_recall_curve
import pandas as pd
from sklearn.metrics import roc_curve

from numpy.random import seed
import csv
import sqlite3
import time
import numpy as np
import random
import pandas as pd
from pandas import DataFrame
import scipy.sparse as sp
import math
import copy

from sklearn.model_selection import KFold
from sklearn.decomposition import PCA
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from sklearn.metrics import accuracy_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import precision_recall_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import average_precision_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.decomposition import KernelPCA

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn.functional as F
import networkx as nx
import warnings
from torch_geometric.nn import GATConv




warnings.filterwarnings("ignore")

import os


seed = 0
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False




# GO resources. These defaults match the standalone GO-GAT script.
# Override with environment variables if the files are stored elsewhere.
GO_OBO_PATH = os.environ.get("GO_OBO_PATH", "./go.obo")
import argparse
parser = argparse.ArgumentParser(description="scMGFGRNS model")
parser.add_argument("--Network", type=str, default="STRING_Dataset",
                    help="network type STRING_Dataset,Specific_Dataset, e.g")
parser.add_argument("--scData", type=str, default="mESC",
                    help="dataset name, e.g. mESC / hESC / mDC ...")
parser.add_argument("--TFs", type=str, default="TFs+500",
                    help="TF setting folder, TFs+500 / TFs+1000")
args, _ = parser.parse_known_args()   # parse_known_args: also safe inside notebooks

DATA_DIR = f"./dataset/scRNA-Seq/{args.Network}/{args.scData}/{args.TFs}"
PSEUDOTIME_PATH = f"./dataset/Pseudotime/PseudoTime_{args.scData}.csv"
GO_BP_PATH = os.environ.get("GO_BP_PATH", f"./{args.scData}_BP_GO_mapped.csv")
GO_HIDDEN_DIM = 128
GO_EMBED_DIM = 128
GO_GAT_DROPOUT = 0.2


def parse_go_obo(file_path):
    """Parse GO is_a hierarchy; edges are stored child -> parent."""
    go_graph = nx.DiGraph()
    current_id = None
    parents = []
    is_obsolete = False

    def save_term():
        if current_id and not is_obsolete:
            go_graph.add_node(current_id)
            for parent in parents:
                go_graph.add_edge(current_id, parent)

    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line == "[Term]":
                save_term()
                current_id, parents, is_obsolete = None, [], False
            elif line.startswith("["):
                save_term()
                current_id, parents, is_obsolete = None, [], False
            elif line.startswith("id: GO:"):
                current_id = line.split("id: ", 1)[1]
            elif line.startswith("is_obsolete: true"):
                is_obsolete = True
            elif line.startswith("is_a: GO:") and current_id:
                parents.append(line.split("is_a:", 1)[1].split()[0])
        save_term()

    valid_nodes = set(go_graph.nodes())
    go_graph.remove_edges_from([
        (child, parent) for child, parent in go_graph.edges()
        if parent not in valid_nodes
    ])
    if not nx.is_directed_acyclic_graph(go_graph):
        raise ValueError("GO ontology graph is not a DAG.")
    if not go_graph.number_of_nodes():
        raise ValueError(f"No GO terms were parsed from {file_path}")
    return go_graph


def restrict_go_graph(go_graph, bp_path):
    """Keep only GO terms annotated to at least one gene, plus all their ancestors.
    The hierarchy is preserved but the graph shrinks from ~40k to a few thousand
    nodes, which makes the GAT far cheaper and far less over-parameterised."""
    bp = pd.read_csv(bp_path, index_col=0)
    bp.index = bp.index.astype(str).str.strip()
    bp = bp.apply(pd.to_numeric, errors="coerce").fillna(0)
    annotated = [t for t in bp.index[(bp.values > 0).any(axis=1)] if t in go_graph]
    keep = set(annotated)
    for t in annotated:
        keep |= nx.ancestors(go_graph, t)
    sub = go_graph.subgraph(keep).copy()
    print(f"GO graph restricted: {go_graph.number_of_nodes()} -> {sub.number_of_nodes()} terms")
    return sub


def build_go_ancestor_sparse(go_graph, all_terms):
    """Sparse equivalent of the original self+ancestor multi-hot matrix."""
    go2idx = {term: i for i, term in enumerate(all_terms)}
    rows, cols = [], []
    for term in all_terms:
        row = go2idx[term]
        related = set(nx.ancestors(go_graph, term))
        related.add(term)
        for ancestor in related:
            if ancestor in go2idx:
                rows.append(row)
                cols.append(go2idx[ancestor])
    indices = torch.tensor([rows, cols], dtype=torch.long)
    values = torch.ones(len(rows), dtype=torch.float32)
    return torch.sparse_coo_tensor(
        indices, values, (len(all_terms), len(all_terms))
    ).coalesce()


def build_gene_go_mapping(bp_path, go2idx):
    """Read BP matrix: rows=GO IDs, columns=gene symbols."""
    bp = pd.read_csv(bp_path, index_col=0)
    bp.index = bp.index.astype(str).str.strip()
    bp.columns = bp.columns.astype(str).str.strip().str.upper()
    gene2go_idx = {}
    for gene in bp.columns:
        values = pd.to_numeric(bp[gene], errors="coerce").fillna(0).to_numpy()
        indices = [go2idx[go_id] for go_id, value in zip(bp.index, values)
                   if value > 0 and go_id in go2idx]
        gene2go_idx[gene] = sorted(set(indices))
    return gene2go_idx


def pad_go_index_lists(index_lists):
    max_len = max(1, max((len(x) for x in index_lists), default=0))
    out = np.full((len(index_lists), max_len), -1, dtype=np.int64)
    for i, indices in enumerate(index_lists):
        if indices:
            out[i, :len(indices)] = np.asarray(indices, dtype=np.int64)
    return out


def prepare():
    def PCC(matrix):
        return matrix.corr(method='pearson').fillna(0.0)

    expression = pd.read_csv(f'{DATA_DIR}/ExpressionData.csv')
    pesudo_time = pd.read_csv(PSEUDOTIME_PATH)
    sequence_embedding = np.load('/home/featurize/work/2026/GO_embedding_tutorial/GO_GAT_pair_embeddings.npy')
    sequence_embedding = (sequence_embedding - sequence_embedding.mean()) / (sequence_embedding.std() + 1e-8)
    seq_zero = np.zeros(sequence_embedding.shape[1], dtype=np.float32)

    # GO annotations and ontology are biological priors only; no GRN labels
    # are used to construct these indices or initialize the GO encoder.
    print("Loading GO ontology and annotations...")
    go_graph = parse_go_obo(GO_OBO_PATH)
    go_graph = restrict_go_graph(go_graph, GO_BP_PATH)
    go_terms = list(go_graph.nodes())
    go2idx = {term: i for i, term in enumerate(go_terms)}
    gene2go_idx = build_gene_go_mapping(GO_BP_PATH, go2idx)
    print(f"GO terms: {len(go_terms)}, annotated genes: "
          f"{sum(bool(v) for v in gene2go_idx.values())}")

    sort_idx = np.argsort(pesudo_time["PseudoTime"].values)
    ExpressionData_sorted = expression.iloc[sort_idx].reset_index(drop=True)
    ExpressionData_sorted.columns = expression.columns
    sim_mat = PCC(expression)
    # per-gene z-score along the pseudotime axis for the GRU branch
    ExpressionData_sorted_z = (ExpressionData_sorted - ExpressionData_sorted.mean()) / \
                              (ExpressionData_sorted.std() + 1e-8)

    feature, traj_feature, label = [], [], []
    tf_go_lists, gene_go_lists = [], []
    network_TF_target = pd.read_csv(
        f'{DATA_DIR}/AllPair.csv'
    )
    network_TF_target.columns = ['tf', 'gene', 'label']

    for _, row in network_TF_target.iterrows():
        #print(_,row)
        tf, gene = row['tf'], row['gene']
        ex_tf, ex_gene = list(sim_mat[tf]), list(sim_mat[gene])
        g_up = str(gene).upper()
        #sequence_gene = (sequence_embedding.loc[g_up].values
        #                 if g_up in sequence_embedding.index else seq_zero)
        # GO vectors are generated inside BERT by the trainable GO-GAT.
        sequence_gene = sequence_embedding[_]
        feature.append(np.hstack((ex_tf, ex_gene, sequence_gene)))

        traj_tf = ExpressionData_sorted_z[tf].values
        traj_gene = ExpressionData_sorted_z[gene].values
        traj_feature.append(np.stack([traj_tf, traj_gene], axis=1))

        tf_go_lists.append(gene2go_idx.get(str(tf).strip().upper(), []))
        gene_go_lists.append(gene2go_idx.get(str(gene).strip().upper(), []))
        label.append(row['label'])

    new_feature = np.asarray(feature, dtype=np.float32)
    traj_feature = np.asarray(traj_feature, dtype=np.float32)
    new_label = np.asarray(label)
    tf_go_idx = pad_go_index_lists(tf_go_lists)
    gene_go_idx = pad_go_index_lists(gene_go_lists)
    event_num = 1
    print("Feature shape (expression PCC + sequence):", new_feature.shape)
    print("Trajectory shape:", traj_feature.shape)
    print("TF GO index shape:", tf_go_idx.shape,
          "Target GO index shape:", gene_go_idx.shape)
    print("Pairs without TF GO annotation:", int((tf_go_idx[:, 0] < 0).sum()))
    print("Pairs without target GO annotation:", int((gene_go_idx[:, 0] < 0).sum()))
    return (new_feature, traj_feature, new_label, event_num,
            tf_go_idx, gene_go_idx, go_terms, go_graph)


class GOTreeEncoder(nn.Module):
    """Trainable GO hierarchy GAT; optimized only by the main GRN loss."""
    def __init__(self, go_graph, all_terms, hidden_dim=GO_HIDDEN_DIM,
                 out_dim=GO_EMBED_DIM):
        super().__init__()
        self.all_terms = list(all_terms)
        self.go2idx = {term: i for i, term in enumerate(self.all_terms)}
        hierarchy_features = build_go_ancestor_sparse(go_graph, self.all_terms)
        self.register_buffer("hierarchy_features", hierarchy_features, persistent=False)

        edges = [(self.go2idx[parent], self.go2idx[child])
                 for child, parent in go_graph.edges()
                 if parent in self.go2idx and child in self.go2idx]
        edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                      if edges else torch.empty((2, 0), dtype=torch.long))
        self.register_buffer("edge_index", edge_index, persistent=False)

        self.struct_proj = nn.Linear(len(self.all_terms), hidden_dim)
        self.gat1 = GATConv(hidden_dim, hidden_dim, heads=4,
                            concat=False, add_self_loops=True)
        self.gat2 = GATConv(hidden_dim, out_dim, heads=4,
                            concat=False, add_self_loops=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(GO_GAT_DROPOUT)

    def forward(self):
        # Sparse multiplication avoids allocating a dense |GO| x |GO| matrix.
        x = torch.sparse.mm(
            self.hierarchy_features, self.struct_proj.weight.t()
        ) + self.struct_proj.bias
        x = self.gat1(x, self.edge_index)
        x = self.dropout(self.norm1(F.gelu(x)))
        x = self.gat2(x, self.edge_index)
        return self.norm2(x)

    @staticmethod
    def mean_pool(go_embeddings, indices):
        valid = indices >= 0
        selected = go_embeddings[indices.clamp(min=0)]
        mask = valid.unsqueeze(-1).to(selected.dtype)
        pooled = (selected * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled * valid.any(dim=1, keepdim=True).to(pooled.dtype)

# In[105]:


class TGIDataset(Dataset):
    def __init__(self, x, traj_x, tf_go_idx, gene_go_idx, y):
        self.len = len(x)
        self.x_data = torch.from_numpy(x)
        self.traj_x = torch.as_tensor(traj_x, dtype=torch.float32)
        self.tf_go_idx = torch.as_tensor(tf_go_idx, dtype=torch.long)
        self.gene_go_idx = torch.as_tensor(gene_go_idx, dtype=torch.long)
        self.y_data = torch.as_tensor(y)

    def __getitem__(self, index):
        return (self.x_data[index], self.traj_x[index],
                self.tf_go_idx[index], self.gene_go_idx[index],
                self.y_data[index])

    def __len__(self):
        return self.len


def add_mask_noise(x, noise_ratio=0.2):
    device = x.device
    batch_size, feature_dim = x.shape
    mask = torch.rand(batch_size, feature_dim, device=device) > noise_ratio
    corrupted_x = x * mask.float()
    return corrupted_x

class GatedLinearunit(nn.Module):
    def __init__(self, emb_dims, lth=None, lora=0):
        super().__init__()
        beta = 1.0 if lth is None else (lth * 8) ** -0.25
        self.u_proj = nn.Linear(emb_dims, emb_dims, bias=False)
        self.v_proj = nn.Linear(emb_dims, emb_dims, bias=False)
        self.o_proj = nn.Linear(emb_dims, emb_dims, bias=False)
        self.norm = SRMSNorm(emb_dims)
        self.lora = lora
        nn.init.xavier_normal_(self.u_proj.weight, gain=beta)
        nn.init.xavier_normal_(self.v_proj.weight, gain=beta)
        nn.init.xavier_normal_(self.o_proj.weight, gain=beta)
        if self.lora > 0:
            self.lora_u = LoraBlock(emb_dims, emb_dims, lora)
            self.lora_v = LoraBlock(emb_dims, emb_dims, lora)
            self.lora_o = LoraBlock(emb_dims, emb_dims, lora)

    def forward(self, x):
        B,  D = x.shape
        #x_flat = x.view(-1, D)
        x_flat = x
        u = self.u_proj(x_flat)
        v = self.v_proj(x_flat)

        if self.lora > 0:
            u += self.lora_u(x_flat)
            v += self.lora_v(x_flat)

        out = u * v
        out = self.o_proj(out)

        if self.lora > 0:
            out += self.lora_o(out)

        # out = self.norm(out)
        return out.view(B, D)


class DAE(torch.nn.Module):  # Joining together
    def __init__(self, vector_size):
        super(DAE, self).__init__()

        self.vector_size = vector_size

        self.l1 = torch.nn.Linear(self.vector_size, (self.vector_size + len_after_AE) // 2)
        self.bn1 = torch.nn.BatchNorm1d((self.vector_size + len_after_AE) // 2)

        hid = (self.vector_size + len_after_AE) // 2
        # NOTE: the old EncoderLayer treated the batch as a sequence, so samples attended to
        # each other (and train/test batches had different composition). Per-sample block instead.
        self.att2 = nn.Sequential(nn.LayerNorm(hid), nn.Linear(hid, hid), nn.GELU())
        self.l2 = torch.nn.Linear((self.vector_size + len_after_AE) // 2, len_after_AE)


        self.glu = GatedLinearunit(len_after_AE)  # GLU after l3
        self.bn_glu = torch.nn.BatchNorm1d(len_after_AE)


        self.l3 = torch.nn.Linear(len_after_AE, (self.vector_size + len_after_AE) // 2)
        self.bn3 = torch.nn.BatchNorm1d((self.vector_size + len_after_AE) // 2)

        self.l4 = torch.nn.Linear((self.vector_size + len_after_AE) // 2, self.vector_size)

        self.dr = torch.nn.Dropout(drop_out_rating)
        self.ac = gelu

    def forward(self, X):

        if self.training:
            X = add_mask_noise(X)
        
        X = self.dr(self.bn1(self.ac(self.l1(X))))

        X = X + self.att2(X)
        X = self.l2(X)   #812


        X = self.glu(X)   #812                       # GLU after l3
        X = self.dr(self.bn_glu(self.ac(X)))             #3142
        
        X_AE = self.dr(self.bn3(self.ac(self.l3(X))))

        X_AE = self.l4(X_AE)

        return X, X_AE



class MultiHeadAttention(torch.nn.Module):
    def __init__(self, input_dim, n_heads, ouput_dim=None):

        super(MultiHeadAttention, self).__init__()
        self.d_k = self.d_v = input_dim // n_heads
        self.n_heads = n_heads
        if ouput_dim == None:
            self.ouput_dim = input_dim
        else:
            self.ouput_dim = ouput_dim
        self.W_Q = torch.nn.Linear(input_dim, self.d_k * self.n_heads, bias=False)
        self.W_K = torch.nn.Linear(input_dim, self.d_k * self.n_heads, bias=False)
        self.W_V = torch.nn.Linear(input_dim, self.d_v * self.n_heads, bias=False)
        self.fc = torch.nn.Linear(self.n_heads * self.d_v, self.ouput_dim, bias=False)

    def forward(self, X):
        ## (S, D) -proj-> (S, D_new) -split-> (S, H, W) -trans-> (H, S, W)
        Q = self.W_Q(X).view(-1, self.n_heads, self.d_k).transpose(0, 1)
        K = self.W_K(X).view(-1, self.n_heads, self.d_k).transpose(0, 1)
        V = self.W_V(X).view(-1, self.n_heads, self.d_v).transpose(0, 1)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(self.d_k)
        # context: [n_heads, len_q, d_v], attn: [n_heads, len_q, len_k]
        attn = torch.nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, V)
        # context: [len_q, n_heads * d_v]
        context = context.transpose(1, 2).reshape(-1, self.n_heads * self.d_v)
        output = self.fc(context)
        return output


# In[107]:


class EncoderLayer(torch.nn.Module):
    def __init__(self, input_dim, n_heads):
        super(EncoderLayer, self).__init__()
        self.attn = MultiHeadAttention(input_dim, n_heads)
        self.AN1 = torch.nn.LayerNorm(input_dim)

        self.l1 = torch.nn.Linear(input_dim, input_dim)
        self.AN2 = torch.nn.LayerNorm(input_dim)

    def forward(self, X):
        output = self.attn(X)
        X = self.AN1(output + X)

        output = self.l1(X)
        X = self.AN2(output + X)

        return X



class SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)



class SRMSNorm(nn.Module):
    def __init__(self, emb_dims):
        super().__init__()
        self.scale = 1.0 / math.sqrt(emb_dims)
        self.eps = 1e-7

    def forward(self, x):
        x_dtype = x.dtype
        x = x.float()
        norm = torch.norm(x * self.scale, p=2, dim=-1, keepdim=True)
        norm = torch.clamp(norm, min=1e-12)
        return (x / norm).to(x_dtype)


class DropPath(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        if not self.training or self.dropout.p == 0.0:
            return x
        B, L, D = x.shape
        mask = torch.ones(B, 1, 1, device=x.device)
        mask = self.dropout(mask)
        return x * mask


class Kernel(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(x)


class LoraBlock(nn.Module):
    def __init__(self, in_dim, out_dim, r):
        super().__init__()
        self.A = nn.Linear(in_dim, r, bias=False)
        self.B = nn.Linear(r, out_dim, bias=False)
        nn.init.zeros_(self.B.weight)
    def forward(self, x):
        return self.B(self.A(x))

    def update_weight(self):
        return self.B.weight @ self.A.weight


class MHRetention(nn.Module):
    def __init__(self, emb_dims, num_heads, lth=None, lora=0):
        super().__init__()
        self.emb_dims = emb_dims
        self.num_heads = num_heads
        self.head_dim = math.ceil(emb_dims / num_heads)
        self.inner_dim = self.head_dim * num_heads
        self.scale = math.sqrt(self.head_dim)
        self.lora = lora
        beta = 1.0 if lth is None else (lth * 8) ** -0.25

        self.q_proj = nn.Linear(emb_dims, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(emb_dims, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(emb_dims, self.inner_dim, bias=False)
        self.u_proj = nn.Linear(emb_dims, self.inner_dim, bias=False)
        self.o_proj = nn.Linear(self.inner_dim, emb_dims, bias=False)
        nn.init.xavier_normal_(self.q_proj.weight, gain=1.0)
        nn.init.xavier_normal_(self.k_proj.weight, gain=1.0)
        nn.init.xavier_normal_(self.v_proj.weight, gain=beta)
        nn.init.xavier_normal_(self.u_proj.weight, gain=beta)
        nn.init.xavier_normal_(self.o_proj.weight, gain=beta)

        self.kernelQ = Kernel()
        self.kernelK = Kernel()
        self.kernelV = nn.Identity()
        self.kernelU = SiLU()

        self.pre_norm = SRMSNorm(emb_dims)
        self.inner_norm = SRMSNorm(self.head_dim)

        if self.lora > 0:
            self.lora_q = LoraBlock(emb_dims, self.inner_dim, lora)
            self.lora_k = LoraBlock(emb_dims, self.inner_dim, lora)
            self.lora_v = LoraBlock(emb_dims, self.inner_dim, lora)
            self.lora_u = LoraBlock(emb_dims, self.inner_dim, lora)
            self.lora_o = LoraBlock(emb_dims, emb_dims, lora)

    def forward(self, x, y=None, v_pos=None, attn_mask=None, seq_mask=None):
        if y is None:
            y = x
        B, L1, D = x.shape
        L2 = y.shape[1]

        q = self.q_proj(x)
        k = self.k_proj(y)
        v = self.v_proj(y)
        u = self.u_proj(x)

        if self.lora > 0:
            q += self.lora_q(x)
            k += self.lora_k(y)
            v += self.lora_v(y)
            u += self.lora_u(x)

        def reshape(t):
            return t.view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        Q = reshape(q)
        K = reshape(k)
        V = reshape(v)
        U = reshape(u)

        Q = self.kernelQ(Q) / self.scale
        K = self.kernelK(K) / self.scale
        V = self.kernelV(V)
        U = self.kernelU(U)

        if seq_mask is not None:
            Q = Q * seq_mask
        if attn_mask is not None:
            K = K * attn_mask
        if v_pos is not None:
            V = V * v_pos

        score = torch.matmul(Q, K.transpose(-1, -2))          # (B, H, L1, L2)
        self.attn_scores = score.detach()

        KV = torch.matmul(K.transpose(-1, -2), V)
        O = torch.matmul(Q, KV)
        O = self.inner_norm(O) * U

        O = O.transpose(1, 2).contiguous().view(B, L1, self.inner_dim)
        O = self.o_proj(O)
        if self.lora > 0:
            O += self.lora_o(O)
        return O,score


class GatedLinearUnit(nn.Module):
    def __init__(self, emb_dims, lth=None, lora=0):
        super().__init__()
        beta = 1.0 if lth is None else (lth * 8) ** -0.25
        self.u_proj = nn.Linear(emb_dims, emb_dims, bias=False)
        self.v_proj = nn.Linear(emb_dims, emb_dims, bias=False)
        self.o_proj = nn.Linear(emb_dims, emb_dims, bias=False)
        self.norm = SRMSNorm(emb_dims)
        self.lora = lora
        nn.init.xavier_normal_(self.u_proj.weight, gain=beta)
        nn.init.xavier_normal_(self.v_proj.weight, gain=beta)
        nn.init.xavier_normal_(self.o_proj.weight, gain=beta)
        if self.lora > 0:
            self.lora_u = LoraBlock(emb_dims, emb_dims, lora)
            self.lora_v = LoraBlock(emb_dims, emb_dims, lora)
            self.lora_o = LoraBlock(emb_dims, emb_dims, lora)

    def forward(self, x):
        B, L, D = x.shape
        x_flat = x.view(-1, D)
        u = self.u_proj(x_flat)
        v = self.v_proj(x_flat)

        if self.lora > 0:
            u += self.lora_u(x_flat)
            v += self.lora_v(x_flat)

        out = u * v
        out = self.o_proj(out)

        if self.lora > 0:
            out += self.lora_o(out)

        # out = self.norm(out)
        return out.view(B, L, D)

class RetentionLayer(nn.Module):
    def __init__(self, emb_dims, num_heads, lth=2, dropout=0.0, lora=0, recompute=False):
        super().__init__()
        self.alpha = (2 * lth) ** 0.25
        self.attn = MHRetention(emb_dims, num_heads, lth, lora)
        self.ffn = GatedLinearUnit(emb_dims, lth, lora)
        self.dropout = nn.Dropout(p=dropout)
        self.post_norm1 = nn.LayerNorm(emb_dims)
        self.post_norm2 = nn.LayerNorm(emb_dims)

    def forward(self, x, **kwargs):
        out,score = self.attn(x, **kwargs)
        self.score = score
        out=self.dropout(out)
        x = self.post_norm1(x * self.alpha + out)
        out = self.dropout(self.ffn(x))
        x = self.post_norm2(x * self.alpha + out)
        return x


class CrossRetentionLayer(nn.Module):
    def __init__(self, emb_dims, num_heads, dropout=0.0, recompute=False):
        super().__init__()
        self.attn1 = MHRetention(emb_dims, num_heads)
        self.attn2 = MHRetention(emb_dims, num_heads)
        self.ffn = GatedLinearUnit(emb_dims)
        self.dropout = nn.Dropout(p=dropout)
        self.post_norm1 = nn.LayerNorm(emb_dims)
        self.post_norm2 = nn.LayerNorm(emb_dims)
        self.post_norm3 = nn.LayerNorm(emb_dims)

    def forward(self, x, y, v_pos=None, attn_mask=None, seq_mask=None):
        out = self.attn1(x)
        x = self.post_norm1(x + self.dropout(out))
        out = self.attn2(x, y=y, v_pos=v_pos, attn_mask=attn_mask, seq_mask=seq_mask)
        x = self.post_norm2(x + self.dropout(out))
        out = self.ffn(x)
        x = self.post_norm3(x + self.dropout(out))
        return x


def gelu(x):
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class BiGRU(nn.Module):

    def __init__(self):

        super().__init__()

        self.gru = nn.GRU(
            input_size=2,
            hidden_size=64,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(
            128,
            812
        )

    def forward(self,x):

        _, h = self.gru(x)                       # h: (2, B, 64)
        out = torch.cat([h[0], h[1]], dim=1)     # forward-final + backward-final

        out = self.fc(out)

        return out


class BERT(torch.nn.Module):
    def __init__(self, input_dim, n_heads, n_layers, event_num, go_encoder):
        super(BERT, self).__init__()

        # X contains expression-PCC features followed by the 768-D sequence vector.
        self.expr_dim = input_dim - 768
        if self.expr_dim <= 0:
            raise ValueError(f"Invalid input_dim={input_dim}; expected expression + 768-D sequence.")

        self.gru = BiGRU()
        self.dae = DAE(self.expr_dim)
        self.go_encoder = go_encoder
        self.proj_GO = torch.nn.Linear(2 * GO_EMBED_DIM, 812)
        self.proj_sequence = torch.nn.Linear(768, 812)

        self.dr = torch.nn.Dropout(drop_out_rating)
        self.input_dim = input_dim
        self.layers = torch.nn.ModuleList(
            [RetentionLayer(812, n_heads, lth=n_layers, dropout=0.1) for _ in range(n_layers)]
        )
        self.AN = torch.nn.LayerNorm(812)
        self.l1 = torch.nn.Linear(812, (len_after_AE + event_num) // 2)
        self.bn1 = torch.nn.BatchNorm1d((len_after_AE + event_num) // 2)
        self.l2 = torch.nn.Linear((len_after_AE + event_num) // 2, event_num)
        self.ac = gelu

    def forward(self, X, traj_x, tf_go_idx, gene_go_idx):
        X_expr = X[:, :self.expr_dim]
        X_sequence = X[:, self.expr_dim:]

        embedding_expr, X_AE = self.dae(X_expr)

        # End-to-end GO branch: ontology GAT -> per-gene mean pooling -> pair concat.
        go_embeddings = self.go_encoder()
        tf_embedding = self.go_encoder.mean_pool(go_embeddings, tf_go_idx)
        gene_embedding = self.go_encoder.mean_pool(go_embeddings, gene_go_idx)
        pair_go_embedding = torch.cat([tf_embedding, gene_embedding], dim=1)
        embedding_GO = self.proj_GO(pair_go_embedding)

        embedding_sequence = self.proj_sequence(X_sequence)
        X_traj = self.gru(traj_x)

        X = torch.cat([
            embedding_expr.unsqueeze(1),
            embedding_GO.unsqueeze(1),
            embedding_sequence.unsqueeze(1),
            X_traj.unsqueeze(1)
        ], dim=1)

        for layer in self.layers:
            X = layer(X)

        X = self.AN(X.mean(dim=1))
        X = self.dr(self.bn1(self.ac(self.l1(X))))
        X = self.l2(X)
        return X, X_AE



class focal_loss(nn.Module):
    def __init__(self, gamma=2):
        super(focal_loss, self).__init__()

        self.gamma = gamma

    def forward(self, preds, labels):
        # assert preds.dim() == 2 and labels.dim()==1
        labels = labels.view(-1, 1)  # [B * S, 1]
        preds = preds.view(-1, preds.size(-1))  # [B * S, C]

        preds_logsoft = F.log_softmax(preds, dim=1)  # 先softmax, 然后取log
        preds_softmax = torch.exp(preds_logsoft)  # softmax

        preds_softmax = preds_softmax.gather(1, labels)  # 这部分实现nll_loss ( crossempty = log_softmax + nll )
        preds_logsoft = preds_logsoft.gather(1, labels)

        loss = -torch.mul(torch.pow((1 - preds_softmax), self.gamma),
                          preds_logsoft)  # torch.pow((1-preds_softmax), self.gamma) 为focal loss中 (1-pt)**γ

        loss = loss.mean()

        return loss


class my_loss(nn.Module):
    def __init__(self):
        super(my_loss, self).__init__()

        self.criteria1 = torch.nn.BCEWithLogitsLoss()
        self.criteria2 = torch.nn.MSELoss()

    def forward(self, X, target, inputs):
        loss = calssific_loss_weight * self.criteria1(X, target.float()) 
        return loss


class my_loss1(nn.Module):
    def __init__(self, pos_weight=None):
        super(my_loss1, self).__init__()

        self.criteria1 = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.criteria2 = torch.nn.MSELoss()

    def forward(self, X, target, inputs, X_AE):
        expr_inputs = inputs[:, :X_AE.size(1)] 
        loss = calssific_loss_weight * self.criteria1(X, target.float()) + \
               self.criteria2(expr_inputs.float(), X_AE) 
        return loss


def mixup(x1, x2, y1, y2, alpha):
    beta = np.random.beta(alpha, alpha)
    x = beta * x1 + (1 - beta) * x2
    y = beta * y1 + (1 - beta) * y2
    return x, y


# In[115]:
def _predict(model, loader):
    model.eval()
    out = []
    with torch.no_grad():
        for x, traj_x, tf_idx, gene_idx, _ in loader:
            logits, _ = model(x.to(device).float(), traj_x.to(device).float(),
                              tf_idx.to(device), gene_idx.to(device))
            out.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def cal_metrics(label, score, threshold=None):
    """AUC / AUPR use the continuous score. Accuracy/recall/precision/F1 use `threshold`,
    which must come from validation data (never from the test labels)."""
    label = np.asarray(label).astype(int)
    score = np.asarray(score, dtype=float).reshape(-1)
    if threshold is None:                      # Youden index on the data given
        fpr, tpr, thr = metrics.roc_curve(label, score)
        threshold = thr[np.argmax(tpr - fpr)]
    pred_one = (score >= threshold).astype(int)
    auc_ = roc_auc_score(label, score)
    aupr = average_precision_score(label, score)
    return (auc_, accuracy_score(label, pred_one),
            recall_score(label, pred_one, zero_division=0),
            precision_score(label, pred_one, zero_division=0),
            f1_score(label, pred_one, zero_division=0), aupr), pred_one


def best_f1_threshold(label, score):
    p, r, t = precision_recall_curve(label, score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return t[int(np.argmax(f1))] if len(t) else 0.5


def BERT_train(model, x_train, traj_train, tf_go_train, gene_go_train,
               y_train, x_test, traj_test, tf_go_test, gene_go_test,
               y_test, event_num):
    y_train = np.asarray(y_train)
    # hold out 10% of the TRAIN fold for model selection + threshold choice
    tr_idx, va_idx = train_test_split(np.arange(len(y_train)), test_size=0.1,
                                      stratify=y_train, random_state=seed)
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    optimizer = AdamW(model.parameters(), lr=learn_rating, weight_decay=weight_decay_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epo_num, eta_min=learn_rating * 0.05)

    def mk(ix, shuffle, drop_last=False):
        ds = TGIDataset(x_train[ix], traj_train[ix], tf_go_train[ix], gene_go_train[ix], y_train[ix])
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    # drop_last avoids a tiny last batch (BatchNorm instability)
    train_loader, val_loader = mk(tr_idx, True, True), mk(va_idx, False)
    test_loader = DataLoader(TGIDataset(x_test, traj_test, tf_go_test, gene_go_test, np.asarray(y_test)),
                             batch_size=batch_size, shuffle=False)

    pos_weight = None
    if USE_POS_WEIGHT:
        n_pos = max(int((y_train[tr_idx] == 1).sum()), 1)
        pos_weight = torch.tensor([(len(tr_idx) - n_pos) / n_pos], device=device).sqrt()
    criterion = my_loss1(pos_weight)
    print("train", len(tr_idx), "val", len(va_idx), "test", len(y_test))

    best_aupr, best_state, bad = -1.0, None, 0
    for epoch in range(epo_num):
        model.train()
        running_loss = 0.0
        for x, traj_x, tf_idx, gene_idx, y in train_loader:
            x, traj_x = x.to(device).float(), traj_x.to(device).float()
            tf_idx, gene_idx = tf_idx.to(device), gene_idx.to(device)
            target = y.to(device).float().unsqueeze(1)
            optimizer.zero_grad()
            logits, x_ae = model(x, traj_x, tf_idx, gene_idx)
            loss = criterion(logits, target, x, x_ae)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        val_score = _predict(model, val_loader)
        val_res, _ = cal_metrics(y_train[va_idx], val_score)
        print('epoch [%d] train_loss: %.4f  val AUC: %.4f  val AUPR: %.4f' %
              (epoch + 1, running_loss / max(len(train_loader), 1), val_res[0], val_res[5]))
        if val_res[5] > best_aupr:
            best_aupr, bad = val_res[5], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                print("early stop at epoch", epoch + 1)
                break

    model.load_state_dict(best_state)
    torch.save(best_state, "model_weights.pth")
    thr = best_f1_threshold(y_train[va_idx], _predict(model, val_loader))
    return _predict(model, test_loader), thr


def cross_val(feature, traj_feature, label, event_num,
              tf_go_idx, gene_go_idx, go_terms, go_graph):
    skf = StratifiedKFold(n_splits=cross_ver_tim, shuffle=True, random_state=seed)
    result = np.zeros(6)

    for fold, (train_index, test_index) in enumerate(skf.split(feature, label), start=1):
        print(f"\n========== Fold {fold}/{cross_ver_tim} ==========")
        fold_go_encoder = GOTreeEncoder(go_graph, go_terms)
        model = BERT(len(feature[0]), bert_n_heads, bert_n_layers,
                     event_num, fold_go_encoder)

        pred_score, thr = BERT_train(
            model,
            feature[train_index], traj_feature[train_index],
            tf_go_idx[train_index], gene_go_idx[train_index], label[train_index],
            feature[test_index], traj_feature[test_index],
            tf_go_idx[test_index], gene_go_idx[test_index], label[test_index],
            event_num
        )
        result_, _ = cal_metrics(label[test_index], pred_score, threshold=thr)
        print("Fold metrics (AUC,ACC,Recall,Prec,F1,AUPR):", np.round(result_, 4))
        result += np.asarray(result_)

    result /= cross_ver_tim
    for name, v in zip(['AUC', 'ACC', 'Recall', 'Precision', 'F1', 'AUPR'], result):
        print(f'{name}: {v:.4f}')

# In[118]:


file_path="/home/zhongle/Data/"

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

bert_n_heads=6
bert_n_layers=4
drop_out_rating=0.2
batch_size=128
len_after_AE= 812
learn_rating=0.0003      # was 1e-5: far too small for training from scratch
epo_num=60
cross_ver_tim=5
cov2KerSize=50
cov1KerSize=25
calssific_loss_weight=5
epoch_changeloss = epo_num // 2
weight_decay_rate=0.01     # AdamW (decoupled)
PATIENCE=12
USE_POS_WEIGHT=False
test_pairs_all=pd.DataFrame()

def save_result(filepath,result_type,result):
    with open(filepath+result_type +'task1'+ '.csv', "w", newline='',encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        for i in result:
            writer.writerow(i)
    return 0


# In[119]:


def main():
    print(f"Network={args.Network}  Dataset={args.scData}  TFs={args.TFs}")
    (new_feature, traj_feature, new_label, event_num,
     tf_go_idx, gene_go_idx, go_terms, go_graph) = prepare()
    print("dataset len", len(new_feature))

    start = time.time()
    cross_val(new_feature, traj_feature, new_label, event_num,
              tf_go_idx, gene_go_idx, go_terms, go_graph)
    #del test_pairs_all['score']
    #test_pairs_all.to_csv('~/test_R/test_venn/mDC-1000.csv',index=False)
    #result_all, result_eve=cross_val(new_feature,new_label,event_num,tf_gene)
    print("time used:", (time.time() - start) / 3600)
    #save_result(file_path,"all",result_all)
    #save_result(file_path,"each",result_eve)


# In[120]:


main()


if __name__ == "__main__":
    main()
