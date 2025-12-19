# Système de Recommandation - Documentation

## Vue d'ensemble

Ce module implémente un système de recommandation complet avec **3 modèles** et un framework d'évaluation.

```
src/recommendation/
├── __init__.py          # Exports du module
├── baseline.py          # Modèle Popularité (Baseline)
├── lsa.py               # Modèle Content-Based (LSA)
├── knn.py               # Modèle Collaborative Filtering (k-NN)
├── evaluate.py          # Framework d'évaluation
├── train.py             # Script CLI d'entraînement
└── README.md            # Cette documentation
```

---

## 📊 Comparaison des Modèles

| Modèle | Type | Principe | Performance |
|--------|------|----------|-------------|
| **Baseline** | Popularité | Recommande les produits les plus populaires | ⭐ Meilleur |
| **LSA** | Content-Based | Similarité textuelle (TF-IDF + SVD) | Moyen |
| **k-NN** | Collaborative | Similarité utilisateurs/items | Faible |

### Résultats d'évaluation (Dataset Music)

| Métrique | Baseline | LSA | k-NN |
|----------|----------|-----|------|
| Precision@5 | **0.0003** | 0.0000 | 0.0001 |
| Recall@5 | **0.0014** | 0.0001 | 0.0001 |
| NDCG@5 | **0.0007** | 0.0001 | 0.0001 |
| Hit Rate@5 | **0.0014** | 0.0002 | 0.0003 |
| MRR | **0.0010** | 0.0002 | 0.0002 |

> **Note** : Le Baseline performe mieux car 88% des utilisateurs ont une seule review (cold start massif).

---

## 1. Baseline Recommender (`baseline.py`)

### Description

Modèle de référence basé sur la **popularité des produits**. Recommande les mêmes produits populaires à tous les utilisateurs.

### Formule du score de popularité

```
score = n_reviews × avg_rating × (1 + log(helpful_votes + 1))
```

### Stratégies disponibles

| Stratégie | Description | Formule |
|-----------|-------------|---------|
| `popularity` | Score combiné (défaut) | reviews × rating × log(helpful) |
| `n_reviews` | Nombre de reviews | count(reviews) |
| `avg_rating` | Note moyenne | mean(rating) |
| `weighted` | Bayesian average | Évite les produits avec peu de reviews |

### Classe `BaselineRecommender`

```python
from src.recommendation import BaselineRecommender

# Initialisation
model = BaselineRecommender(strategy='popularity')

# Entraînement
model.fit(df)  # df avec colonnes ['asin', 'rating', 'helpful_vote', 'user_id']

# Recommandation
recommendations = model.recommend(n=10)
# Retourne: [{'asin': 'B00003CXKT', 'score': 12825.23, 'rank': 1, ...}, ...]

# Recommandation avec exclusion
recommendations = model.recommend(n=10, exclude_items=['B00003CXKT'])

# Recommandation batch
results = model.recommend_batch(user_ids=['user1', 'user2'], n=10)

# Sauvegarde/Chargement
model.save('models/baseline_scores.csv')
model.load('models/baseline_scores.csv')
```

### Méthodes

| Méthode | Description | Paramètres |
|---------|-------------|------------|
| `fit(df)` | Calcule les scores de popularité | `df`: DataFrame |
| `recommend(user_id, n, exclude_items)` | Recommande N produits | `n`: int, `exclude_items`: list |
| `recommend_batch(user_ids, n, user_history)` | Recommandations pour plusieurs users | `user_ids`: list |
| `get_top_products(n)` | Retourne le top N produits | `n`: int |
| `save(path)` | Sauvegarde en CSV | `path`: str |
| `load(path)` | Charge depuis CSV | `path`: str |

---

## 2. LSA Recommender (`lsa.py`)

### Description

Modèle **Content-Based** utilisant l'analyse sémantique latente (LSA) pour recommander des produits similaires basés sur le contenu textuel des reviews.

### Pipeline

```
1. Agrégation du texte par produit (title + text)
2. Vectorisation TF-IDF (max_features=10000)
3. Réduction dimensionnelle SVD (n_components=100)
4. Calcul de similarité cosinus à la volée
```

### Classe `LSARecommender`

```python
from src.recommendation import LSARecommender

# Initialisation
model = LSARecommender(
    n_components=100,      # Dimensions latentes
    max_features=10000,    # Features TF-IDF max
    min_df=5,              # Fréquence min des termes
    max_df=0.95            # Fréquence max des termes
)

# Entraînement
model.fit(df)  # df avec colonnes ['asin', 'title', 'text', 'rating']

# Produits similaires à un produit donné
similar = model.get_similar_products('B00003CXKT', n=10)
# Retourne: [{'asin': 'B00005JKM5', 'similarity': 0.8791, 'rank': 1}, ...]

# Recommandation pour un utilisateur (basée sur son historique)
recommendations = model.recommend(
    user_id='user123',
    n=10,
    user_history=['B00003CXKT', 'B00005JKM5']  # Produits déjà achetés
)

# Sauvegarde/Chargement
model.save('models/lsa_model.pkl')
model.load('models/lsa_model.pkl')
```

### Méthodes

| Méthode | Description | Paramètres |
|---------|-------------|------------|
| `fit(df)` | Entraîne TF-IDF + SVD | `df`: DataFrame |
| `get_similar_products(asin, n, exclude_self)` | Produits similaires | `asin`: str |
| `recommend(user_id, n, exclude_items, user_history)` | Recommandations | `user_history`: list |
| `recommend_for_evaluation(...)` | Interface pour évaluation | Compatible avec `evaluate.py` |
| `save(path)` | Sauvegarde en pickle | `path`: str |
| `load(path)` | Charge depuis pickle | `path`: str |

### Paramètres TF-IDF

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `max_features` | 10,000 | Limite le vocabulaire |
| `min_df` | 5 | Ignore les termes rares |
| `max_df` | 0.95 | Ignore les termes trop fréquents |
| `ngram_range` | (1, 2) | Unigrams et bigrams |
| `stop_words` | 'english' | Supprime les stop words |

---

## 3. k-NN Recommender (`knn.py`)

### Description

Modèle **Collaborative Filtering** utilisant k-Nearest Neighbors pour recommander des produits basés sur la similarité entre utilisateurs ou items.

### Modes disponibles

| Mode | Description | Principe |
|------|-------------|----------|
| `item` | Item-Based CF (défaut) | "Les utilisateurs qui ont aimé X aiment aussi Y" |
| `user` | User-Based CF | "Les utilisateurs similaires à toi ont aimé Y" |

### Pipeline

```
1. Construction de la matrice User-Item (sparse)
2. Filtrage des users/items avec peu d'interactions
3. Normalisation et entraînement k-NN
4. Recommandation basée sur les k plus proches voisins
```

### Classe `KNNRecommender`

```python
from src.recommendation import KNNRecommender

# Initialisation
model = KNNRecommender(
    k=20,                    # Nombre de voisins
    mode='item',             # 'item' ou 'user'
    min_interactions=2,      # Minimum d'interactions
    metric='cosine'          # Métrique de distance
)

# Entraînement
model.fit(df)  # df avec colonnes ['user_id', 'asin', 'rating']

# Recommandation pour un utilisateur
recommendations = model.recommend(user_id='user123', n=10)
# Retourne: [{'asin': 'B000GR7A3M', 'score': 10.12, 'rank': 1}, ...]

# Sauvegarde/Chargement
model.save('models/knn_model.pkl')
model.load('models/knn_model.pkl')
```

### Méthodes

| Méthode | Description | Paramètres |
|---------|-------------|------------|
| `fit(df)` | Construit la matrice et entraîne k-NN | `df`: DataFrame |
| `recommend(user_id, n, exclude_items)` | Recommandations | `user_id`: str |
| `recommend_for_evaluation(...)` | Interface pour évaluation | Compatible avec `evaluate.py` |
| `save(path)` | Sauvegarde en pickle | `path`: str |
| `load(path)` | Charge depuis pickle | `path`: str |

### Gestion du Cold Start

- **Utilisateur inconnu** : Retourne une liste vide `[]`
- **Filtrage** : Exclut les users/items avec moins de `min_interactions`

---

## 4. Framework d'Évaluation (`evaluate.py`)

### Description

Module d'évaluation avec **split temporel** et métriques de ranking standard.

### Métriques implémentées

| Métrique | Description | Formule |
|----------|-------------|---------|
| **Precision@K** | Proportion d'items recommandés pertinents | hits / K |
| **Recall@K** | Proportion d'items pertinents recommandés | hits / total_relevant |
| **NDCG@K** | Normalized Discounted Cumulative Gain | DCG / IDCG |
| **Hit Rate@K** | 1 si au moins un hit, 0 sinon | binary |
| **MRR** | Mean Reciprocal Rank | 1 / position_premier_hit |

### Classe `RecommenderEvaluator`

```python
from src.recommendation.evaluate import RecommenderEvaluator

# Initialisation
evaluator = RecommenderEvaluator(k_values=[5, 10, 20])

# Split temporel (80% train, 20% test)
train_df, test_df = evaluator.temporal_split(df, train_ratio=0.8)

# Évaluation d'un modèle
results = evaluator.evaluate(model, train_df, test_df)
# Retourne: {'precision@5': 0.0003, 'recall@5': 0.0014, ...}

# Comparaison de plusieurs modèles
models = {
    'Baseline': BaselineRecommender(),
    'LSA': LSARecommender(),
    'k-NN': KNNRecommender()
}
comparison_df = evaluator.compare_models(models, train_df, test_df)
```

### Fonctions de métriques individuelles

```python
from src.recommendation.evaluate import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate_at_k,
    mrr
)

recommended = ['item1', 'item2', 'item3']
relevant = ['item2', 'item5']

precision = precision_at_k(recommended, relevant, k=3)  # 0.33
recall = recall_at_k(recommended, relevant, k=3)        # 0.50
ndcg = ndcg_at_k(recommended, relevant, k=3)            # 0.63
hit = hit_rate_at_k(recommended, relevant, k=3)         # 1.0
rr = mrr(recommended, relevant)                          # 0.50
```

---

## 5. Script d'Entraînement (`train.py`)

### Description

Script CLI pour entraîner et évaluer les modèles de recommandation.

### Usage

```bash
# Baseline (défaut)
python src/recommendation/train.py --model baseline --strategy popularity

# LSA
python src/recommendation/train.py --model lsa --n_components 100 --max_features 10000

# k-NN
python src/recommendation/train.py --model knn --k 20 --knn_mode item

# Comparer les stratégies Baseline
python src/recommendation/train.py --compare

# Sauvegarder le modèle
python src/recommendation/train.py --model baseline --save
```

### Options

| Option | Description | Défaut |
|--------|-------------|--------|
| `--model` | Modèle à entraîner (`baseline`, `lsa`, `knn`) | `baseline` |
| `--dataset` | Dataset à utiliser | `music` |
| `--strategy` | Stratégie Baseline | `popularity` |
| `--n_components` | Composantes SVD pour LSA | `100` |
| `--max_features` | Features TF-IDF pour LSA | `10000` |
| `--k` | Nombre de voisins pour k-NN | `20` |
| `--knn_mode` | Mode k-NN (`user`, `item`) | `item` |
| `--min_interactions` | Min interactions pour k-NN | `2` |
| `--compare` | Comparer les stratégies Baseline | `False` |
| `--save` | Sauvegarder le modèle | `False` |

---

## 6. Utilisation Rapide

### Installation des dépendances

```bash
pip install pandas numpy scikit-learn scipy
```

---

## 7. Architecture Technique

### Diagramme de classes

```
┌─────────────────────────────────────────────────────────────────┐
│                    BaselineRecommender                          │
├─────────────────────────────────────────────────────────────────┤
│ - strategy: str                                                 │
│ - product_scores: DataFrame                                     │
│ - global_mean: float                                            │
├─────────────────────────────────────────────────────────────────┤
│ + fit(df) → self                                                │
│ + recommend(user_id, n, exclude_items) → List[Dict]             │
│ + recommend_batch(user_ids, n, user_history) → Dict             │
│ + save(path) / load(path)                                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      LSARecommender                             │
├─────────────────────────────────────────────────────────────────┤
│ - n_components: int                                             │
│ - vectorizer: TfidfVectorizer                                   │
│ - svd: TruncatedSVD                                             │
│ - product_vectors: ndarray                                      │
├─────────────────────────────────────────────────────────────────┤
│ + fit(df) → self                                                │
│ + get_similar_products(asin, n) → List[Dict]                    │
│ + recommend(user_id, n, user_history) → List[Dict]              │
│ + save(path) / load(path)                                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      KNNRecommender                             │
├─────────────────────────────────────────────────────────────────┤
│ - k: int                                                        │
│ - mode: str ('user' | 'item')                                   │
│ - user_item_matrix: csr_matrix                                  │
│ - knn_model: NearestNeighbors                                   │
├─────────────────────────────────────────────────────────────────┤
│ + fit(df) → self                                                │
│ + recommend(user_id, n, exclude_items) → List[Dict]             │
│ + save(path) / load(path)                                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                   RecommenderEvaluator                          │
├─────────────────────────────────────────────────────────────────┤
│ - k_values: List[int]                                           │
│ - results: Dict                                                 │
├─────────────────────────────────────────────────────────────────┤
│ + temporal_split(df, train_ratio) → (train, test)               │
│ + evaluate(model, train_df, test_df) → Dict                     │
│ + compare_models(models, train_df, test_df) → DataFrame         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 8. Fichiers de sortie

| Fichier | Description | Format |
|---------|-------------|--------|
| `models/baseline_scores.csv` | Scores de popularité | CSV |
| `models/lsa_model.pkl` | Modèle LSA complet | Pickle |
| `models/knn_item_model.pkl` | Modèle k-NN Item-Based | Pickle |
| `models/knn_user_model.pkl` | Modèle k-NN User-Based | Pickle |
| `outputs/baseline_comparison.csv` | Comparaison des stratégies | CSV |

---

## 9. Limitations et Améliorations Futures

### Limitations actuelles

| Limitation | Cause | Impact |
|------------|-------|--------|
| Cold start massif | 88% users avec 1 review | LSA et k-NN peu efficaces |
| Sparsité 99.998% | Peu d'interactions | k-NN difficile |
| Pas de features produit | Données limitées | Content-based limité au texte |

### Améliorations possibles

1. **Modèle hybride** : Combiner Baseline + LSA + k-NN
2. **Co-achats** : Exploiter les paires de produits achetés ensemble
3. **Familles produit** : Utiliser `parent_asin` pour recommander des variantes
4. **Deep Learning** : Implémenter un modèle de type Neural Collaborative Filtering
5. **Embeddings** : Utiliser des word embeddings (Word2Vec, BERT) au lieu de TF-IDF

---

## 10. Références

- **EDA exploratoire** : `EDA/exploratoire.ipynb`
- **EDA avancée** : `EDA/analysis.ipynb`
- **Pipeline ETL** : `ETL/README.md`
- **Données nettoyées** : `data/processed/music_clean.csv`
