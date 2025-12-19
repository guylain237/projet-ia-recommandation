# 🎯 Amazon Reviews Recommender System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.3+-green.svg)](https://pandas.pydata.org/)

Système de recommandation de produits basé sur les reviews Amazon, implémentant 3 approches différentes : **Popularité (Baseline)**, **Content-Based (LSA)** et **Collaborative Filtering (k-NN)**.

---

## 📋 Table des matières

- [Vue d'ensemble](#-vue-densemble)
- [Architecture du projet](#-architecture-du-projet)
- [Installation](#-installation)
- [Données](#-données)
- [Pipeline ETL](#-pipeline-etl)
- [Analyse Exploratoire (EDA)](#-analyse-exploratoire-eda)
- [Modèles de Recommandation](#-modèles-de-recommandation)
- [Évaluation](#-évaluation)
- [Utilisation](#-utilisation)
- [Résultats](#-résultats)
- [Auteur](#-auteur)

---

## 🎯 Vue d'ensemble

Ce projet implémente un système de recommandation complet avec :

| Composant | Description |
|-----------|-------------|
| **ETL** | Pipeline d'extraction, transformation et chargement des données |
| **EDA** | Analyse exploratoire pour guider les choix de modélisation |
| **Modèles** | 3 approches de recommandation (Baseline, LSA, k-NN) |
| **Évaluation** | Framework avec métriques standard (Precision, Recall, NDCG, MRR) |

### Workflow

```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  Données    │───▶│    ETL      │───▶│    EDA      │───▶│  Modèles    │
│  Brutes     │    │  Pipeline   │    │  Analyse    │    │  Recomm.    │
│  (JSONL)    │    │             │    │             │    │             │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

---

## 📁 Architecture du projet

```
projet/
├── 📄 README.md                 # Ce fichier
├── 📄 requirements.txt          # Dépendances Python
├── 📄 .gitignore               # Fichiers ignorés par Git
│
├── 📂 data/                     # Données (non versionnées)
│   ├── *.jsonl                  # Données brutes Amazon Reviews
│   └── processed/               # Données nettoyées (CSV)
│       ├── music_clean.csv
│       ├── beauty_clean.csv
│       ├── appliances_clean.csv
│       ├── health_clean.csv
│       └── software_clean.csv
│
├── 📂 EDA/                      # Analyse Exploratoire
│   ├── exploratoire.ipynb       # EDA initiale (avant ETL)
│   └── analysis.ipynb           # EDA avancée (pour modèles)
│
├── 📂 ETL/                      # Pipeline ETL
│   ├── README.md                # Documentation ETL
│   ├── extract.py               # Extraction des données
│   ├── transform.py             # Transformation et nettoyage
│   ├── load.py                  # Chargement et sauvegarde
│   └── run_etl.py               # Script CLI principal
│
├── 📂 src/                      # Code source
│   └── recommendation/          # Module de recommandation
│       ├── README.md            # Documentation des modèles
│       ├── __init__.py          # Exports du module
│       ├── baseline.py          # Modèle Popularité
│       ├── lsa.py               # Modèle Content-Based (LSA)
│       ├── knn.py               # Modèle Collaborative (k-NN)
│       ├── evaluate.py          # Framework d'évaluation
│       └── train.py             # Script d'entraînement
│
├── 📂 models/                   # Modèles entraînés (non versionnés)
│   ├── baseline_scores.csv
│   ├── lsa_model.pkl
│   └── knn_model.pkl
│
└── 📂 outputs/                  # Résultats et rapports
    └── baseline_comparison.csv
```

---

## 🚀 Installation

### Prérequis

- Python 3.8+
- pip

### Installation des dépendances

```bash
# Cloner le repository
git clone https://github.com/votre-username/amazon-reviews-recommender.git
cd amazon-reviews-recommender

# Créer un environnement virtuel
python -m venv env
source env/bin/activate  # Linux/Mac
env\Scripts\activate     # Windows

# Installer les dépendances
pip install pandas numpy scikit-learn scipy matplotlib seaborn jupyter
```

### Dépendances principales

| Package | Version | Usage |
|---------|---------|-------|
| `pandas` | ≥1.3 | Manipulation des données |
| `numpy` | ≥1.20 | Calculs numériques |
| `scikit-learn` | ≥1.0 | TF-IDF, SVD, k-NN |
| `scipy` | ≥1.7 | Matrices sparse |
| `matplotlib` | ≥3.4 | Visualisations |
| `seaborn` | ≥0.11 | Visualisations avancées |
| `jupyter` | ≥1.0 | Notebooks EDA |

---

## 📊 Données

### Source

Les données proviennent du dataset **Amazon Reviews** (2023) disponible sur [Amazon Reviews Dataset](https://amazon-reviews-2023.github.io/).

### Datasets disponibles

| Dataset | Reviews | Produits | Utilisateurs | Taille |
|---------|---------|----------|--------------|--------|
| **Digital Music** | 128,764 | 70,429 | 109,814 | 107 MB |
| All Beauty | ~1M | - | - | 346 MB |
| Appliances | ~3M | - | - | 1 GB |
| Health & Personal Care | ~800K | - | - | 260 MB |
| Software | ~6M | - | - | 2 GB |

### Structure des données

```json
{
  "rating": 5.0,
  "title": "Great album!",
  "text": "This is one of the best albums I've ever heard...",
  "asin": "B00003CXKT",
  "parent_asin": "B00003CXKT",
  "user_id": "AGKHLEW2SOWHNMFQIJGBECAF7INQ",
  "timestamp": 1588615855070,
  "helpful_vote": 3,
  "verified_purchase": true
}
```

---

## 🔄 Pipeline ETL

Le pipeline ETL nettoie et prépare les données brutes pour l'analyse et la modélisation.

### Exécution

```bash
# Dataset par défaut (music)
python ETL/run_etl.py

# Dataset spécifique
python ETL/run_etl.py --dataset beauty

# Tous les datasets
python ETL/run_etl.py --all

# Format Parquet
python ETL/run_etl.py --format parquet
```

### Étapes de transformation

| Étape | Description |
|-------|-------------|
| 1. Hashable | Conversion des listes/dicts en tuples |
| 2. Colonnes | Suppression de la colonne `images` (91% vide) |
| 3. Doublons | Suppression des doublons |
| 4. Types | Conversion `timestamp` → datetime, `rating` → int |
| 5. Texte | Création de la colonne `content` (title + text) |
| 6. Features | Ajout de `text_length`, `year`, `month`, `category` |

📚 **Documentation complète** : [`ETL/README.md`](ETL/README.md)

---

## 🔍 Analyse Exploratoire (EDA)

### Notebooks

| Notebook | Description | Objectif |
|----------|-------------|----------|
| `exploratoire.ipynb` | EDA initiale | Guider l'ETL |
| `analysis.ipynb` | EDA avancée | Guider les modèles |

### Insights clés

| Découverte | Impact |
|------------|--------|
| 91% colonne `images` vide | Supprimée dans ETL |
| 88% utilisateurs avec 1 review | Cold start massif → Baseline performant |
| Sparsité 99.998% | k-NN difficile |
| Distribution notes asymétrique | Majorité 5★ |

---

## 🤖 Modèles de Recommandation

### 1. Baseline (Popularité)

Recommande les produits les plus populaires à tous les utilisateurs.

```python
from src.recommendation import BaselineRecommender

model = BaselineRecommender(strategy='popularity')
model.fit(df)
recommendations = model.recommend(n=10)
```

**Formule** : `score = n_reviews × avg_rating × (1 + log(helpful_votes + 1))`

### 2. LSA (Content-Based)

Recommande des produits similaires basés sur le contenu textuel des reviews.

```python
from src.recommendation import LSARecommender

model = LSARecommender(n_components=100)
model.fit(df)
similar = model.get_similar_products('B00003CXKT', n=10)
```

**Pipeline** : TF-IDF → TruncatedSVD → Similarité Cosinus

### 3. k-NN (Collaborative Filtering)

Recommande des produits basés sur la similarité entre utilisateurs ou items.

```python
from src.recommendation import KNNRecommender

model = KNNRecommender(k=20, mode='item')
model.fit(df)
recommendations = model.recommend(user_id='user123', n=10)
```

📚 **Documentation complète** : [`src/recommendation/README.md`](src/recommendation/README.md)

---

## 📈 Évaluation

### Métriques

| Métrique | Description |
|----------|-------------|
| **Precision@K** | Proportion d'items recommandés pertinents |
| **Recall@K** | Proportion d'items pertinents recommandés |
| **NDCG@K** | Normalized Discounted Cumulative Gain |
| **Hit Rate@K** | Au moins un item pertinent dans le top-K |
| **MRR** | Mean Reciprocal Rank |

### Split temporel

- **Train** : 80% des données (avant 2020-08-30)
- **Test** : 20% des données (après 2020-08-30)

---

## 💻 Utilisation

### Entraînement des modèles

```bash
# Baseline
python src/recommendation/train.py --model baseline --strategy popularity

# LSA
python src/recommendation/train.py --model lsa --n_components 100

# k-NN
python src/recommendation/train.py --model knn --k 20 --knn_mode item

# Comparer les stratégies Baseline
python src/recommendation/train.py --compare

# Sauvegarder le modèle
python src/recommendation/train.py --model baseline --save
```

### Exemple d'utilisation en Python

```python
import pandas as pd
from src.recommendation import BaselineRecommender
from src.recommendation.evaluate import RecommenderEvaluator

# Charger les données
df = pd.read_csv('data/processed/music_clean.csv')

# Entraîner le modèle
model = BaselineRecommender(strategy='popularity')
model.fit(df)

# Obtenir des recommandations
recommendations = model.recommend(n=10)
for rec in recommendations:
    print(f"{rec['rank']}. {rec['asin']} - Score: {rec['score']:.2f}")

# Évaluer le modèle
evaluator = RecommenderEvaluator(k_values=[5, 10, 20])
train_df, test_df = evaluator.temporal_split(df, train_ratio=0.8)
results = evaluator.evaluate(model, train_df, test_df)
```

---

## 📊 Résultats

### Comparaison des modèles (Dataset Music)

| Modèle | Precision@10 | Recall@10 | NDCG@10 | Hit Rate@10 | MRR |
|--------|--------------|-----------|---------|-------------|-----|
| **Baseline** | **0.0003** | **0.0014** | **0.0007** | **0.0014** | **0.0010** |
| LSA | 0.0000 | 0.0001 | 0.0001 | 0.0002 | 0.0002 |
| k-NN | 0.0001 | 0.0001 | 0.0001 | 0.0003 | 0.0002 |

### Analyse des résultats

> **Le Baseline surpasse les autres modèles** en raison du cold start massif (88% des utilisateurs n'ont qu'une seule review).

| Facteur | Impact |
|---------|--------|
| Cold start | LSA et k-NN ne peuvent pas personnaliser |
| Sparsité 99.998% | k-NN manque de voisins similaires |
| Données limitées | Pas assez d'interactions pour le CF |

---

## 🔮 Améliorations futures

- [ ] **Modèle hybride** : Combiner Baseline + LSA + k-NN
- [ ] **Co-achats** : Exploiter les paires de produits achetés ensemble
- [ ] **Familles produit** : Utiliser `parent_asin` pour les variantes
- [ ] **Deep Learning** : Neural Collaborative Filtering
- [ ] **Embeddings** : Word2Vec ou BERT au lieu de TF-IDF

---

## 👤 Auteur

**Projet réalisé dans le cadre du Bloc 5 - Architecture IA**

---

## 📄 Licence

Ce projet est à usage éducatif uniquement.

---

## 📚 Références

- [Amazon Reviews Dataset 2023](https://amazon-reviews-2023.github.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Recommender Systems Handbook](https://www.springer.com/gp/book/9780387858203)
#   p r o j e t - i a - r e c o m m a n d a t i o n  
 