"""
app.py — Serveur Flask pour l'interface web LightGCN
Lance avec : python app.py
Interface disponible sur : http://localhost:5000
"""

from flask import Flask, jsonify, request, render_template, send_from_directory
from flask_cors import CORS
import torch
import numpy as np
import pandas as pd
import os
import threading
import time
import json
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

app = Flask(__name__, static_folder="web/static", template_folder="web/templates")
CORS(app)

# ── Globals ──────────────────────────────────────────────
model_state   = {"loaded": False, "training": False, "error": None}
training_log  = []
data_obj      = None
model_obj     = None
cfg_obj       = None

# ─────────────────────────────────────────────────────────
# 1. PAGE PRINCIPALE
# ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ─────────────────────────────────────────────────────────
# 2. ÉTAT DU SYSTÈME
# ─────────────────────────────────────────────────────────
@app.route("/api/status")
def status():
    data_ready  = os.path.exists("data/ml-latest-small/ratings.csv")
    model_ready = os.path.exists("results/best_model.pt")

    stats = {}
    if data_ready:
        try:
            df = pd.read_csv("data/ml-latest-small/ratings.csv")
            stats = {
                "total_ratings": int(len(df)),
                "users":         int(df["userId"].nunique()),
                "movies":        int(df["movieId"].nunique()),
                "avg_rating":    round(float(df["rating"].mean()), 2),
            }
        except Exception:
            pass

    history = []
    history_path = "results/training_history.csv"
    if os.path.exists(history_path):
        try:
            h = pd.read_csv(history_path)
            history = h.to_dict(orient="records")
        except Exception:
            pass

    return jsonify({
        "data_ready":   data_ready,
        "model_ready":  model_ready,
        "training":     model_state["training"],
        "model_loaded": model_state["loaded"],
        "error":        model_state["error"],
        "stats":        stats,
        "history":      history,
    })


# ─────────────────────────────────────────────────────────
# 3. TÉLÉCHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────
@app.route("/api/download-data", methods=["POST"])
def download_data():
    def do_download():
        try:
            from download_data import download
            download()
        except Exception as e:
            model_state["error"] = str(e)
    t = threading.Thread(target=do_download, daemon=True)
    t.start()
    return jsonify({"message": "Téléchargement lancé…"})


# ─────────────────────────────────────────────────────────
# 4. ENTRAÎNEMENT
# ─────────────────────────────────────────────────────────
@app.route("/api/train", methods=["POST"])
def train_model():
    global model_obj, data_obj, cfg_obj, training_log

    if model_state["training"]:
        return jsonify({"error": "Entraînement déjà en cours"}), 400

    params = request.get_json(force=True) or {}
    training_log = []

    def do_train():
        global model_obj, data_obj, cfg_obj
        model_state["training"] = True
        model_state["error"]    = None
        try:
            from lightgcn import Config, MovieLensData, LightGCN, BPRDataset, evaluate
            from torch.utils.data import DataLoader
            import torch.optim as optim

            cfg = Config()
            cfg.EMBED_DIM  = int(params.get("embed_dim",  cfg.EMBED_DIM))
            cfg.N_LAYERS   = int(params.get("n_layers",   cfg.N_LAYERS))
            cfg.LR         = float(params.get("lr",       cfg.LR))
            cfg.DECAY      = float(params.get("decay",    cfg.DECAY))
            cfg.EPOCHS     = int(params.get("epochs",     cfg.EPOCHS))
            cfg.BATCH_SIZE = int(params.get("batch_size", cfg.BATCH_SIZE))
            cfg.TOPK       = int(params.get("topk",       cfg.TOPK))
            os.makedirs(cfg.RESULT_DIR, exist_ok=True)

            data    = MovieLensData(cfg)
            dataset = BPRDataset(data.train_pairs, data.train_user_items, data.n_items)
            loader  = DataLoader(dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)

            mdl = LightGCN(data.n_users, data.n_items, cfg).to(cfg.DEVICE)
            opt = optim.Adam(mdl.parameters(), lr=cfg.LR)

            best_recall = 0.0
            history_rows = []

            for epoch in range(1, cfg.EPOCHS + 1):
                mdl.train()
                t0 = time.time()
                total_loss = 0.0

                for uid, pos, neg in loader:
                    uid = uid.to(cfg.DEVICE)
                    pos = pos.to(cfg.DEVICE)
                    neg = neg.to(cfg.DEVICE)
                    ue, ie = mdl(data.norm_graph)
                    loss, _ = mdl.bpr_loss(ue[uid], ie[pos], ie[neg], cfg.DECAY)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    total_loss += loss.item()

                avg_loss = total_loss / len(loader)

                if epoch % 5 == 0 or epoch == 1:
                    recall, ndcg = evaluate(mdl, data, cfg)
                    elapsed = round(time.time() - t0, 1)
                    row = {"epoch": epoch, "loss": round(avg_loss, 4),
                           "recall": round(recall, 4), "ndcg": round(ndcg, 4),
                           "time": elapsed}
                    training_log.append(row)
                    history_rows.append(row)
                    if recall > best_recall:
                        best_recall = recall
                        torch.save(mdl.state_dict(),
                                   os.path.join(cfg.RESULT_DIR, "best_model.pt"))

            pd.DataFrame(history_rows).to_csv(
                os.path.join(cfg.RESULT_DIR, "training_history.csv"), index=False)

            model_obj = mdl
            data_obj  = data
            cfg_obj   = cfg
            model_state["loaded"] = True

        except Exception as e:
            import traceback
            model_state["error"] = traceback.format_exc()
        finally:
            model_state["training"] = False

    t = threading.Thread(target=do_train, daemon=True)
    t.start()
    return jsonify({"message": "Entraînement lancé…"})


@app.route("/api/train-log")
def train_log():
    return jsonify({"log": training_log, "training": model_state["training"],
                    "error": model_state["error"]})


# ─────────────────────────────────────────────────────────
# 5. CHARGEMENT DU MODÈLE EXISTANT
# ─────────────────────────────────────────────────────────
@app.route("/api/load-model", methods=["POST"])
def load_model():
    global model_obj, data_obj, cfg_obj
    try:
        from lightgcn import Config, MovieLensData, LightGCN
        cfg  = Config()
        data = MovieLensData(cfg)
        mdl  = LightGCN(data.n_users, data.n_items, cfg).to(cfg.DEVICE)
        ckpt = os.path.join(cfg.RESULT_DIR, "best_model.pt")
        mdl.load_state_dict(torch.load(ckpt, map_location=cfg.DEVICE))
        mdl.eval()
        model_obj = mdl
        data_obj  = data
        cfg_obj   = cfg
        model_state["loaded"] = True
        model_state["error"]  = None
        return jsonify({"message": "Modèle chargé avec succès"})
    except Exception as e:
        import traceback
        return jsonify({"error": traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────
# 6. RECOMMANDATIONS
# ─────────────────────────────────────────────────────────
@app.route("/api/recommend", methods=["POST"])
def recommend():
    if not model_state["loaded"] or model_obj is None:
        return jsonify({"error": "Modèle non chargé"}), 400

    body    = request.get_json(force=True) or {}
    user_id = int(body.get("user_id", 1))
    topk    = int(body.get("topk", 10))

    try:
        data = data_obj
        mdl  = model_obj

        if user_id not in data.user2id:
            return jsonify({"error": f"Utilisateur {user_id} introuvable"}), 404

        uid = data.user2id[user_id]
        with torch.no_grad():
            ue, ie = mdl(data.norm_graph)
            scores = (ie @ ue[uid]).cpu().numpy()

        for train_iid in data.train_user_items.get(uid, set()):
            scores[train_iid] = -np.inf

        top_iids  = np.argsort(-scores)[:topk]
        movies_df = pd.read_csv(os.path.join(cfg_obj.DATA_DIR, "movies.csv"))
        movie_info = movies_df.set_index("movieId")

        recs = []
        for rank, iid in enumerate(top_iids, 1):
            mid   = data.id2item[iid]
            title = movie_info.loc[mid, "title"]  if mid in movie_info.index else f"Film {mid}"
            genre = movie_info.loc[mid, "genres"] if mid in movie_info.index else ""
            recs.append({
                "rank":    rank,
                "movieId": int(mid),
                "title":   str(title),
                "genres":  str(genre),
                "score":   round(float(scores[iid]), 3),
            })

        # Films vus à l'entraînement
        seen_iids = list(data.train_user_items.get(uid, set()))[:8]
        seen = []
        for iid in seen_iids:
            mid   = data.id2item[iid]
            title = movie_info.loc[mid, "title"]  if mid in movie_info.index else f"Film {mid}"
            genre = movie_info.loc[mid, "genres"] if mid in movie_info.index else ""
            seen.append({"movieId": int(mid), "title": str(title), "genres": str(genre)})

        return jsonify({
            "user_id":      user_id,
            "internal_uid": uid,
            "recommendations": recs,
            "seen_sample":     seen,
        })

    except Exception as e:
        import traceback
        return jsonify({"error": traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────
# 7. LISTE DES UTILISATEURS
# ─────────────────────────────────────────────────────────
@app.route("/api/users")
def list_users():
    try:
        df = pd.read_csv("data/ml-latest-small/ratings.csv")
        counts = df.groupby("userId").size().reset_index(name="n_ratings")
        counts = counts.sort_values("n_ratings", ascending=False).head(50)
        return jsonify(counts.to_dict(orient="records"))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────
# 8. MÉTRIQUES FINALES
# ─────────────────────────────────────────────────────────
@app.route("/api/metrics")
def metrics():
    path = "results/training_history.csv"
    if not os.path.exists(path):
        return jsonify({"error": "Aucun historique trouvé"}), 404
    df = pd.read_csv(path)
    best = df.loc[df["recall"].idxmax()]
    return jsonify({
        "history":      df.to_dict(orient="records"),
        "best_epoch":   int(best["epoch"]),
        "best_recall":  round(float(best["recall"]), 4),
        "best_ndcg":    round(float(best["ndcg"]),   4),
        "final_loss":   round(float(df.iloc[-1]["loss"]), 4),
    })


if __name__ == "__main__":
    print("=" * 55)
    print("  LightGCN — Interface Web")
    print("  http://localhost:5000")
    print("=" * 55)
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)