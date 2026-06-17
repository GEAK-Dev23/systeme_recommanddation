# Réseaux de neurones convolutifs pour systèmes de recommandations

> **ANI-IA 4028 · Projet TP** | Étudiant : GOUFAN A ETONG ARMEL KEVIN · MATRICULE : 22P015

Implémentation complète de **LightGCN** (_Light Graph Convolutional Network_) pour la recommandation de films sur le jeu de données **MovieLens-Latest-Small**, avec évaluation par Recall et NDCG.

---

## Architecture du projet

```
lightgcn-recommender/
├── data/                        # Données MovieLens (auto-téléchargées)
│   └── ml-latest-small/
│       ├── ratings.csv
│       └── movies.csv
├── src/
│   ├── download_data.py         # Script de téléchargement du dataset
│   ├── lightgcn.py              # Modèle LightGCN + entraînement BPR
│   └── evaluate.py              # Évaluation, courbes, visualisation PCA
├── results/                     # Checkpoints et métriques (auto-générés)
├── requirements.txt
└── README.md
```

---

## Bases théoriques

### Graph Convolutional Network (GCN)

Un GCN propage les informations entre nœuds voisins d'un graphe. Pour la recommandation, on construit un **graphe biparti utilisateur-article** et on propage les embeddings :

$$E^{(k+1)} = \tilde{A} \cdot E^{(k)} \cdot W^{(k)}$$

### LightGCN — Simplification

LightGCN supprime la transformation linéaire $W$ et l'activation non-linéaire :

$$E^{(k+1)} = \tilde{A} \cdot E^{(k)}$$

Où $\tilde{A} = D^{-1/2} A D^{-1/2}$ est la matrice d'adjacence normalisée.

**Embedding final** = moyenne de tous les layers :

$$E^{*} = \frac{1}{K+1} \sum_{k=0}^{K} E^{(k)}$$

### BPR Loss (Bayesian Personalised Ranking)

$$\mathcal{L}_{BPR} = -\sum_{(u,i,j)} \log \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \lambda \|\Theta\|^2$$

Avec $i$ un article **positif** (interagi) et $j$ un article **négatif** (non interagi).

---

## Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/GEAK-Dev23/lightgcn-recommender.git
cd lightgcn-recommender

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Télécharger les données MovieLens
python src/download_data.py

# 4. Entraîner le modèle
python src/lightgcn.py

# 5. Évaluer et visualiser
python src/evaluate.py
```

---

## Résultats attendus

| Métrique  | Valeur typique |
| --------- | -------------- |
| Recall@20 | ~0.17 – 0.22   |
| NDCG@20   | ~0.10 – 0.14   |

---

## Hyperparamètres

| Paramètre         | Valeur |
| ----------------- | ------ |
| Embedding dim     | 64     |
| Nombre de layers  | 3      |
| Learning rate     | 1e-3   |
| Régularisation L2 | 1e-4   |
| Batch size        | 1024   |
| Epochs            | 50     |
| Top-K             | 20     |

---

## Métriques d'évaluation

**Recall@K** : proportion des articles pertinents retrouvés parmi les K recommandations.

$$\text{Recall@K} = \frac{|\text{items pertinents} \cap \text{Top-K}|}{|\text{items pertinents}|}$$

**NDCG@K** (Normalized Discounted Cumulative Gain) : tient compte de la position des items pertinents.

$$\text{NDCG@K} = \frac{DCG@K}{IDCG@K}, \quad DCG@K = \sum_{r=1}^{K} \frac{\mathbb{1}[i_r \in \mathcal{R}_u]}{\log_2(r+1)}$$

---

## Licence

Projet académique — ANI-IA 4028
