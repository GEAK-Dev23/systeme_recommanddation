import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import scipy.sparse as sp
from torch.utils.data import Dataset, DataLoader
import os
import time
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────
class Config:
    # Paths
    DATA_DIR   = "data/ml-latest-small"
    RESULT_DIR = "results"

    # Model hyperparameters
    EMBED_DIM  = 64        # Embedding dimension
    N_LAYERS   = 3         # Number of GCN propagation layers
    BATCH_SIZE = 1024      # Training batch size
    LR         = 1e-3      # Learning rate
    DECAY      = 1e-4      # L2 regularization weight
    EPOCHS     = 50        # Training epochs
    TOPK       = 20        # Top-K for evaluation
    NEG_RATIO  = 1         # Negative samples per positive

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# 2. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
class MovieLensData:
    """Load and preprocess MovieLens dataset into user-item interaction graph."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ratings_path = os.path.join(cfg.DATA_DIR, "ratings.csv")

        print("=" * 60)
        print("  Loading MovieLens Dataset")
        print("=" * 60)
        self._load()
        self._split()
        self._build_graph()
        self._print_stats()

    def _load(self):
        df = pd.read_csv(self.ratings_path)
        # Keep only positive interactions (rating >= 3.5)
        df = df[df["rating"] >= 3.5][["userId", "movieId"]].drop_duplicates()

        # Re-index users and items to contiguous IDs starting from 0
        users = df["userId"].unique()
        items = df["movieId"].unique()
        self.user2id = {u: i for i, u in enumerate(users)}
        self.item2id = {m: i for i, m in enumerate(items)}
        self.id2user = {i: u for u, i in self.user2id.items()}
        self.id2item = {i: m for m, i in self.item2id.items()}

        df["uid"] = df["userId"].map(self.user2id)
        df["iid"] = df["movieId"].map(self.item2id)
        self.df = df

        self.n_users = len(users)
        self.n_items = len(items)

    def _split(self):
        """Leave-one-out split: last interaction per user goes to test set."""
        self.df = self.df.sort_values(["uid"])
        # Group interactions per user
        user_groups = self.df.groupby("uid")
        train_data, test_data = [], []
        for uid, group in user_groups:
            iids = group["iid"].tolist()
            if len(iids) < 2:
                train_data.extend([(uid, i) for i in iids])
            else:
                test_data.append((uid, iids[-1]))
                train_data.extend([(uid, i) for i in iids[:-1]])

        self.train_pairs = train_data
        self.test_pairs  = test_data

        # Build user -> item sets for fast lookup
        self.train_user_items = {}
        for uid, iid in train_pairs if False else self.train_pairs:
            self.train_user_items.setdefault(uid, set()).add(iid)

        self.test_user_items = {}
        for uid, iid in self.test_pairs:
            self.test_user_items.setdefault(uid, set()).add(iid)

    def _build_graph(self):
        """
        Build normalised bipartite adjacency matrix for LightGCN.

        Adjacency block:
            A = [ 0   R  ]
                [ R^T 0  ]

        Normalised: D^{-1/2} A D^{-1/2}
        """
        n_u, n_i = self.n_users, self.n_items
        rows, cols = zip(*self.train_pairs)
        data = np.ones(len(rows))

        # User-item interaction matrix R (n_users × n_items)
        R = sp.csr_matrix((data, (list(rows), list(cols))), shape=(n_u, n_i))

        # Full bipartite adjacency (n_users+n_items × n_users+n_items)
        upper = sp.hstack([sp.csr_matrix((n_u, n_u)), R])
        lower = sp.hstack([R.T, sp.csr_matrix((n_i, n_i))])
        A = sp.vstack([upper, lower]).tocsr().astype(np.float32)

        # Degree-based normalisation  D^{-1/2} A D^{-1/2}
        degree = np.array(A.sum(axis=1)).flatten()
        d_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0)
        D = sp.diags(d_inv_sqrt)
        norm_A = D @ A @ D

        # Convert to torch sparse tensor
        norm_A = norm_A.tocoo()
        indices = torch.from_numpy(
            np.vstack([norm_A.row, norm_A.col]).astype(np.int64)
        )
        values  = torch.from_numpy(norm_A.data)
        size    = torch.Size(norm_A.shape)
        self.norm_graph = torch.sparse_coo_tensor(
            indices, values, size, dtype=torch.float32
        ).to(self.cfg.DEVICE)

    def _print_stats(self):
        print(f"  Users      : {self.n_users:,}")
        print(f"  Items      : {self.n_items:,}")
        print(f"  Train pairs: {len(self.train_pairs):,}")
        print(f"  Test pairs : {len(self.test_pairs):,}")
        sparsity = 1 - len(self.train_pairs) / (self.n_users * self.n_items)
        print(f"  Sparsity   : {sparsity:.4%}")
        print("=" * 60)


# ─────────────────────────────────────────────
# 3. BPR TRAINING DATASET
# ─────────────────────────────────────────────
class BPRDataset(Dataset):
    """
    Bayesian Personalised Ranking dataset.
    For each positive (u, i) sample a negative item j not interacted with by u.
    """

    def __init__(self, train_pairs, train_user_items, n_items):
        self.pairs            = train_pairs
        self.train_user_items = train_user_items
        self.n_items          = n_items

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        uid, pos = self.pairs[idx]
        # Sample a negative item
        while True:
            neg = np.random.randint(0, self.n_items)
            if neg not in self.train_user_items.get(uid, set()):
                break
        return uid, pos, neg


# ─────────────────────────────────────────────
# 4. LIGHTGCN MODEL
# ─────────────────────────────────────────────
class LightGCN(nn.Module):
    """
    LightGCN: removes feature transformation and non-linear activation
    from standard GCN, keeping only neighbourhood aggregation.

    Final embedding = mean of embeddings at each layer (including layer 0).
    """

    def __init__(self, n_users: int, n_items: int, cfg: Config):
        super().__init__()
        self.n_users  = n_users
        self.n_items  = n_items
        self.n_layers = cfg.N_LAYERS
        self.device   = cfg.DEVICE

        # Learnable base embeddings  E^(0)
        self.user_embed = nn.Embedding(n_users, cfg.EMBED_DIM)
        self.item_embed = nn.Embedding(n_items, cfg.EMBED_DIM)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embed.weight)
        nn.init.xavier_uniform_(self.item_embed.weight)

    def forward(self, norm_graph):
        """
        Multi-layer light graph convolution.
        Returns final user & item embeddings (mean pooling across layers).
        """
        # Concatenate all embeddings into one matrix  [E_u ; E_i]
        all_embed = torch.cat(
            [self.user_embed.weight, self.item_embed.weight], dim=0
        )  # (n_users+n_items, d)

        embed_list = [all_embed]  # layer 0

        for _ in range(self.n_layers):
            # E^(k+1) = Ã · E^(k)   (Ã = normalised adjacency)
            all_embed = torch.sparse.mm(norm_graph, all_embed)
            embed_list.append(all_embed)

        # Final embedding: average across all layers
        final = torch.mean(torch.stack(embed_list, dim=0), dim=0)

        users_final = final[: self.n_users]
        items_final = final[self.n_users :]
        return users_final, items_final

    # ── BPR loss ──────────────────────────────────────────────────────────
    def bpr_loss(self, users_e, pos_items_e, neg_items_e, decay):
        """
        BPR loss:  -Σ log σ(e_u · e_i  −  e_u · e_j)  +  λ·‖params‖²
        """
        pos_scores = (users_e * pos_items_e).sum(dim=1)
        neg_scores = (users_e * neg_items_e).sum(dim=1)
        bpr        = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-10).mean()

        # L2 regularisation on base (layer-0) embeddings only
        reg = decay * (
            self.user_embed.weight.norm(2).pow(2) +
            self.item_embed.weight.norm(2).pow(2)
        ) / 2
        return bpr + reg, bpr.item()


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, data: MovieLensData, cfg: Config):
    """Compute Recall@K and NDCG@K on the test set."""
    model.eval()
    users_e, items_e = model(data.norm_graph)

    recalls, ndcgs = [], []
    K = cfg.TOPK

    for uid, true_items in data.test_user_items.items():
        # Score all items
        u_e   = users_e[uid]                      # (d,)
        scores = (items_e @ u_e).cpu().numpy()    # (n_items,)

        # Mask training items (exclude already-seen)
        for train_iid in data.train_user_items.get(uid, set()):
            scores[train_iid] = -np.inf

        # Top-K predicted items
        top_k = np.argpartition(-scores, K)[:K]
        top_k = top_k[np.argsort(-scores[top_k])]

        # Recall@K
        hits = [1 if i in true_items else 0 for i in top_k]
        recall = sum(hits) / len(true_items)
        recalls.append(recall)

        # NDCG@K
        dcg  = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
        idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(true_items), K)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return float(np.mean(recalls)), float(np.mean(ndcgs))


# ─────────────────────────────────────────────
# 6. TRAINING LOOP
# ─────────────────────────────────────────────
def train(cfg: Config):
    # Data
    data    = MovieLensData(cfg)
    dataset = BPRDataset(data.train_pairs, data.train_user_items, data.n_items)
    loader  = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)

    # Model & optimiser
    model = LightGCN(data.n_users, data.n_items, cfg).to(cfg.DEVICE)
    opt   = optim.Adam(model.parameters(), lr=cfg.LR)

    best_recall, best_ndcg = 0.0, 0.0
    history = []

    print(f"\n  Device : {cfg.DEVICE}")
    print(f"  Layers : {cfg.N_LAYERS}   |  Embed dim: {cfg.EMBED_DIM}")
    print(f"  Epochs : {cfg.EPOCHS}  |  Batch    : {cfg.BATCH_SIZE}")
    print("=" * 60)

    for epoch in range(1, cfg.EPOCHS + 1):
        model.train()
        t0 = time.time()
        total_loss, total_bpr = 0.0, 0.0

        for uid, pos, neg in loader:
            uid = uid.to(cfg.DEVICE)
            pos = pos.to(cfg.DEVICE)
            neg = neg.to(cfg.DEVICE)

            users_e, items_e = model(data.norm_graph)
            u_e   = users_e[uid]
            pos_e = items_e[pos]
            neg_e = items_e[neg]

            loss, bpr = model.bpr_loss(u_e, pos_e, neg_e, cfg.DECAY)
            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            total_bpr  += bpr

        # Evaluate every 5 epochs
        if epoch % 5 == 0 or epoch == 1:
            recall, ndcg = evaluate(model, data, cfg)
            elapsed = time.time() - t0
            print(
                f"  Epoch {epoch:3d}/{cfg.EPOCHS} | "
                f"Loss: {total_loss/len(loader):.4f} | "
                f"Recall@{cfg.TOPK}: {recall:.4f} | "
                f"NDCG@{cfg.TOPK}: {ndcg:.4f} | "
                f"Time: {elapsed:.1f}s"
            )
            history.append({
                "epoch": epoch, "loss": total_loss / len(loader),
                "recall": recall, "ndcg": ndcg
            })
            if recall > best_recall:
                best_recall, best_ndcg = recall, ndcg
                torch.save(model.state_dict(), os.path.join(cfg.RESULT_DIR, "best_model.pt"))

    print("=" * 60)
    print(f"  Best Recall@{cfg.TOPK}: {best_recall:.4f}")
    print(f"  Best NDCG@{cfg.TOPK}  : {best_ndcg:.4f}")
    print("=" * 60)

    # Save history
    pd.DataFrame(history).to_csv(
        os.path.join(cfg.RESULT_DIR, "training_history.csv"), index=False
    )
    return model, data, history, best_recall, best_ndcg


# ─────────────────────────────────────────────
# 7. RECOMMENDATION INFERENCE
# ─────────────────────────────────────────────
@torch.no_grad()
def recommend_for_user(model, data: MovieLensData, user_id_original: int,
                        cfg: Config, top_k: int = 10):
    """Generate Top-K movie recommendations for a given original MovieLens user ID."""
    model.eval()
    if user_id_original not in data.user2id:
        print(f"User {user_id_original} not found.")
        return []

    uid    = data.user2id[user_id_original]
    users_e, items_e = model(data.norm_graph)
    u_e    = users_e[uid]
    scores = (items_e @ u_e).cpu().numpy()

    # Mask training items
    for train_iid in data.train_user_items.get(uid, set()):
        scores[train_iid] = -np.inf

    top_iids = np.argsort(-scores)[:top_k]
    top_movies = [data.id2item[i] for i in top_iids]

    # Load movie titles
    movies_path = os.path.join(cfg.DATA_DIR, "movies.csv")
    movies_df   = pd.read_csv(movies_path)
    movie_info  = movies_df.set_index("movieId")

    print(f"\n  Top-{top_k} Recommendations for User {user_id_original}:")
    print("  " + "-" * 50)
    recs = []
    for rank, mid in enumerate(top_movies, 1):
        title  = movie_info.loc[mid, "title"] if mid in movie_info.index else f"Movie {mid}"
        genres = movie_info.loc[mid, "genres"] if mid in movie_info.index else ""
        score  = scores[data.item2id[mid]]
        print(f"  {rank:2d}. {title:<45} ({genres[:30]})  score={score:.3f}")
        recs.append({"rank": rank, "movieId": mid, "title": title,
                     "genres": genres, "score": float(score)})
    return recs


# ─────────────────────────────────────────────
# 8. ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    cfg = Config()
    os.makedirs(cfg.RESULT_DIR, exist_ok=True)

    model, data, history, best_recall, best_ndcg = train(cfg)

    # Demo: generate recommendations for user 1
    recs = recommend_for_user(model, data, user_id_original=1, cfg=cfg, top_k=10)
