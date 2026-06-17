import torch
import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from lightgcn import LightGCN, MovieLensData, Config, evaluate, recommend_for_user


def plot_training_curve(history_path: str, out_dir: str):
    try:
        import matplotlib.pyplot as plt
        df = pd.read_csv(history_path)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle("LightGCN Training Curves — MovieLens-Small", fontsize=13)

        axes[0].plot(df["epoch"], df["loss"], "b-o", ms=4)
        axes[0].set_title("BPR Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(df["epoch"], df["recall"], "g-o", ms=4)
        axes[1].set_title(f"Recall@{Config.TOPK}")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Recall")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(df["epoch"], df["ndcg"], "r-o", ms=4)
        axes[2].set_title(f"NDCG@{Config.TOPK}")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("NDCG")
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(out_dir, "training_curves.png")
        plt.savefig(path, dpi=150)
        print(f"  Training curve saved → {path}")
        plt.close()
    except ImportError:
        print("  matplotlib not installed; skipping plot.")


def plot_embeddings(users_e: torch.Tensor, items_e: torch.Tensor, out_dir: str,
                    n_sample: int = 300):
    try:
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA

        ue = users_e.cpu().numpy()[:n_sample]
        ie = items_e.cpu().numpy()[:n_sample]
        combined = np.vstack([ue, ie])
        pca = PCA(n_components=2, random_state=42)
        xy  = pca.fit_transform(combined)

        plt.figure(figsize=(8, 6))
        plt.scatter(xy[:n_sample, 0], xy[:n_sample, 1],
                    c="steelblue", alpha=0.5, s=20, label="Users")
        plt.scatter(xy[n_sample:, 0], xy[n_sample:, 1],
                    c="tomato", alpha=0.5, s=20, label="Items")
        plt.title("LightGCN Embeddings — PCA 2D (sample)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.legend()
        plt.tight_layout()
        path = os.path.join(out_dir, "embeddings_pca.png")
        plt.savefig(path, dpi=150)
        print(f"  Embedding PCA saved  → {path}")
        plt.close()
    except ImportError:
        print("  sklearn/matplotlib not installed; skipping PCA plot.")


def main():
    cfg  = Config()
    data = MovieLensData(cfg)

    model = LightGCN(data.n_users, data.n_items, cfg).to(cfg.DEVICE)
    ckpt  = os.path.join(cfg.RESULT_DIR, "best_model.pt")
    if not os.path.exists(ckpt):
        print(f"No checkpoint found at {ckpt}. Run lightgcn.py first.")
        return

    model.load_state_dict(torch.load(ckpt, map_location=cfg.DEVICE))
    model.eval()

    print("\n  === Final Evaluation ===")
    recall, ndcg = evaluate(model, data, cfg)
    print(f"  Recall@{cfg.TOPK} : {recall:.4f}")
    print(f"  NDCG@{cfg.TOPK}   : {ndcg:.4f}")

    # Plots
    history_path = os.path.join(cfg.RESULT_DIR, "training_history.csv")
    if os.path.exists(history_path):
        plot_training_curve(history_path, cfg.RESULT_DIR)

    with torch.no_grad():
        users_e, items_e = model(data.norm_graph)
    plot_embeddings(users_e, items_e, cfg.RESULT_DIR)

    # Sample recommendations for first 3 users
    sample_users = list(data.user2id.keys())[:3]
    for u in sample_users:
        recommend_for_user(model, data, u, cfg, top_k=5)


if __name__ == "__main__":
    main()
