# Pipeline ETL - Documentation

## Vue d'ensemble

Ce pipeline ETL (Extract, Transform, Load) a été conçu pour préparer les données Amazon Reviews en vue de la construction d'un système de recommandation.

**L'exploration EDA a été réalisée AVANT l'ETL** pour identifier les transformations nécessaires.

---

## 📊 Exploration EDA préalable

Avant de construire le pipeline ETL, une analyse exploratoire approfondie a été réalisée dans le notebook `EDA/exploratoire.ipynb`. Cette exploration a permis d'identifier :

### Datasets analysés

| Dataset | Fichier source | Lignes brutes | Après nettoyage |
|---------|----------------|---------------|-----------------|
| Beauty | `All_Beauty.jsonl` | 701,528 | 694,253 |
| Appliances | `Appliances.jsonl` | 2,128,605 | 2,105,949 |
| Music | `Digital_Music.jsonl` | 130,434 | 128,764 |
| Software | `Software.jsonl` | 4,880,181 | 4,829,124 |
| Health | `Health_and_Personal_Care.jsonl` | 494,121 | 488,991 |

### Problèmes identifiés lors de l'EDA

1. **Objets non-hashables** : Les colonnes `images` contiennent des listes/dictionnaires qui empêchent la détection des doublons
2. **Doublons** : Entre 1,670 (music) et 51,057 (software) doublons détectés
3. **Colonne inutile** : `images` est vide dans 91% des cas (tuples vides)
4. **Types incorrects** : `timestamp` en string au lieu de datetime
5. **Texte à nettoyer** : Valeurs manquantes dans `title` et `text`

### Colonnes conservées pour le modèle

| Colonne | Utilité |
|---------|---------|
| `rating` | Score de satisfaction → matrice user-item pour **k-NN** |
| `text` + `title` | Contenu textuel → **LSA** (TF-IDF + réduction dimensionnelle) |
| `asin` | Identifiant unique des produits (variante spécifique) |
| `parent_asin` | Identifiant du produit parent → recommander des produits de la même famille |
| `user_id` | Identifiant unique des utilisateurs |
| `timestamp` | Split temporel train/test |
| `helpful_vote` | Pondération de la qualité des reviews |
| `verified_purchase` | Filtrage des achats vérifiés |

---

## 🏗️ Architecture du Pipeline

```
ETL/
├── extract.py      # Chargement des données brutes (JSONL)
├── transform.py    # Nettoyage et transformation
├── load.py         # Sauvegarde en CSV/Parquet
├── run_etl.py      # Script principal CLI
└── README.md       # Cette documentation
```

---

## 📥 EXTRACT (`extract.py`)

### Fonction principale

```python
def extract(dataset_name: str) -> pd.DataFrame
```

### Datasets disponibles

```python
DATASETS = {
    'beauty': 'All_Beauty.jsonl',
    'appliances': 'Appliances.jsonl',
    'music': 'Digital_Music.jsonl',
    'software': 'Software.jsonl',
    'health': 'Health_and_Personal_Care.jsonl'
}
```

### Ce que fait cette étape

1. Vérifie que le dataset demandé existe
2. Charge le fichier JSONL avec `pd.read_json(filepath, lines=True)`
3. Affiche les informations de base (lignes, colonnes)

### Exemple d'utilisation

```python
from extract import extract

df_raw = extract('music')
# Output: 130,434 lignes, 10 colonnes
```

---

## 🔄 TRANSFORM (`transform.py`)

### Fonction principale

```python
def transform(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame
```

### Étapes de transformation

| Étape | Description | Justification (EDA) |
|-------|-------------|---------------------|
| **1. Conversion hashable** | Convertit listes/dicts en tuples | Permet la détection des doublons |
| **2. Suppression colonnes** | Supprime `images` | 91% de valeurs vides |
| **3. Suppression doublons** | `drop_duplicates()` | 1,670 doublons dans music |
| **4. Conversion types** | `timestamp` → datetime, `rating` → int | Types incorrects détectés |
| **5. Nettoyage texte** | Remplit NaN, crée `content` = title + text | Valeurs manquantes |
| **6. Feature Engineering** | Ajoute `text_length`, `year`, `month`, `category` | Features utiles pour l'analyse |

### Fonction de conversion hashable

```python
def _make_hashable(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les colonnes non-hashables (list, dict, ndarray) en tuples."""
```

Cette fonction résout le problème identifié dans l'EDA où les colonnes contenant des listes empêchaient `drop_duplicates()`.

### Exemple d'utilisation

```python
from extract import extract
from transform import transform

df_raw = extract('music')
df_clean = transform(df_raw, 'music')
# Output: 128,764 lignes (1,670 doublons supprimés)
```

---

## 💾 LOAD (`load.py`)

### Fonction principale

```python
def load(df: pd.DataFrame, dataset_name: str, output_format: str = 'csv') -> Path
```

### Formats de sortie

| Format | Avantages | Utilisation |
|--------|-----------|-------------|
| **CSV** | Universel, lisible, compatible Excel | Analyse, partage |
| **Parquet** | Compact, rapide, typé | Production, gros volumes |

### Pourquoi CSV plutôt que JSONL ?

L'EDA a montré que les données nettoyées sont **tabulaires plates** (plus de listes imbriquées). Le format CSV est donc optimal :

- **2-5x plus rapide** à charger avec `pd.read_csv()`
- **Plus compact** (pas de répétition des noms de colonnes)
- **Compatible** avec tous les outils d'analyse

### Exemple d'utilisation

```python
from load import load

output_path = load(df_clean, 'music', 'csv')
# Output: data/processed/music_clean.csv (108 MB)
```

---

## 🚀 Lancement du Pipeline

### Script principal (`run_etl.py`)

```bash
# Exécuter sur music (défaut)
python ETL/run_etl.py

# Exécuter sur un dataset spécifique
python ETL/run_etl.py --dataset beauty

# Exécuter sur tous les datasets
python ETL/run_etl.py --all

# Sauvegarder en Parquet
python ETL/run_etl.py --format parquet
```

### Options disponibles

| Option | Description | Défaut |
|--------|-------------|--------|
| `--dataset`, `-d` | Dataset à traiter | `music` |
| `--all`, `-a` | Traiter tous les datasets | `False` |
| `--format`, `-f` | Format de sortie (`csv` ou `parquet`) | `csv` |

### Exemple de sortie

```
============================================================
PIPELINE ETL - MUSIC
Début: 2024-12-18 22:30:00
============================================================

============================================================
EXTRACT: Chargement de music
============================================================
Fichier: data/Digital_Music.jsonl
Chargement en cours...
✓ Chargé avec succès
  Lignes: 130,434
  Colonnes: 10

============================================================
TRANSFORM: Nettoyage de music
============================================================

[1/6] Conversion des objets non-hashables...
  ✓ Terminé

[2/6] Suppression des colonnes inutiles...
  ✓ Colonnes supprimées: ['images']

[3/6] Suppression des doublons...
  ✓ Doublons supprimés: 1,670 (1.28%)

[4/6] Conversion des types...
  ✓ timestamp → datetime, rating → int, helpful_vote → int

[5/6] Nettoyage du texte...
  ✓ Colonne 'content' créée (title + text)

[6/6] Feature Engineering...
  ✓ Features ajoutées: text_length, year, month, category

────────────────────────────────────────
RÉSUMÉ TRANSFORMATION:
  Lignes initiales: 130,434
  Lignes finales: 128,764
  Réduction: 1.28%
  Produits uniques: 70,519
  Utilisateurs uniques: 100,952
  Période: 1997-09-18 → 2023-09-06

============================================================
LOAD: Sauvegarde de music
============================================================
Sauvegarde en CSV: data/processed/music_clean.csv

✓ Sauvegarde réussie
  Fichier: music_clean.csv
  Taille: 102.95 MB
  Lignes: 128,764
  Colonnes: 14

============================================================
✓ PIPELINE TERMINÉ AVEC SUCCÈS
  Dataset: music
  Fichier: data/processed/music_clean.csv
  Durée: 12.3 secondes
============================================================
```

---

## 📁 Structure des données

### Entrée (JSONL brut)

```json
{"rating": 5, "title": "Nice", "text": "Great product...", "images": [], "asin": "B004RQ2IRG", "parent_asin": "B004RQ2IRG", "user_id": "AFUOYIZBU3...", "timestamp": 1618973813292, "helpful_vote": 0, "verified_purchase": true}
```

### Sortie (CSV nettoyé)

| Colonne | Type | Description |
|---------|------|-------------|
| `rating` | int | Note de 1 à 5 |
| `title` | str | Titre de la review |
| `text` | str | Contenu de la review |
| `asin` | str | ID produit (variante) |
| `parent_asin` | str | ID produit parent |
| `user_id` | str | ID utilisateur |
| `timestamp` | datetime | Date de la review |
| `helpful_vote` | int | Votes "utile" |
| `verified_purchase` | bool | Achat vérifié |
| `content` | str | title + text combinés |
| `text_length` | int | Longueur du texte |
| `year` | int | Année de la review |
| `month` | int | Mois de la review |
| `category` | str | Catégorie du dataset |

---

## 🔗 Utilisation avec le système de recommandation

Les données nettoyées sont utilisées par les modèles de recommandation :

```python
# Charger les données nettoyées
import pandas as pd
df = pd.read_csv('data/processed/music_clean.csv')

# Utiliser avec les modèles
from src.recommendation import BaselineRecommender, LSARecommender, KNNRecommender

model = BaselineRecommender(strategy='popularity')
model.fit(df)
recommendations = model.recommend(n=10)
```

---

## 📈 Résultats de l'ETL

| Métrique | Valeur |
|----------|--------|
| Lignes brutes | 130,434 |
| Lignes nettoyées | 128,764 |
| Doublons supprimés | 1,670 (1.28%) |
| Colonnes supprimées | 1 (`images`) |
| Colonnes ajoutées | 4 (`content`, `text_length`, `year`, `month`, `category`) |
| Produits uniques | 70,519 |
| Utilisateurs uniques | 100,952 |
| Période couverte | 1997 → 2023 |

---

## 🧪 Tests

```bash
# Tester l'extraction
python ETL/extract.py

# Tester la transformation
python ETL/transform.py

# Tester le chargement
python ETL/load.py

# Pipeline complet
python ETL/run_etl.py --dataset music
```

---

## 📚 Références

- **EDA exploratoire** : `EDA/exploratoire.ipynb`
- **EDA avancée** : `EDA/analysis.ipynb`
- **Modèles de recommandation** : `src/recommendation/`

---

## 🔗 Lien entre EDA et Recommandation

### Insights de `analysis.ipynb` utilisés dans les modèles

L'analyse avancée (`EDA/analysis.ipynb`) a été réalisée **APRÈS l'ETL** pour guider la conception des modèles de recommandation.

#### 1. Baseline (Popularité) → `src/recommendation/baseline.py`

| Insight EDA | Implémentation |
|-------------|----------------|
| Score = n_reviews × avg_rating × log(helpful_vote) | Stratégie `popularity` |
| Top 20 produits les plus populaires identifiés | Recommandations cold-start |
| Distribution asymétrique des notes (majorité 5★) | Pondération par helpful_vote |

#### 2. LSA (Content-Based) → `src/recommendation/lsa.py`

| Insight EDA | Implémentation |
|-------------|----------------|
| Mots-clés fréquents : music, album, songs, sound | TF-IDF sur `title + text` |
| Longueur moyenne reviews : 340 caractères | `max_features=10000` |
| 27.9% reviews très courtes (<50 car) | Agrégation par produit |

#### 3. k-NN (Collaborative) → `src/recommendation/knn.py`

| Insight EDA | Implémentation |
|-------------|----------------|
| 88% utilisateurs avec 1 seule review | `min_interactions=2` |
| Sparsité matrice : 99.998% | Mode `item` (moins sparse) |
| 53,095 produits avec 1 seule review | Filtrage des items rares |

#### 4. Évaluation → `src/recommendation/evaluate.py`

| Insight EDA | Implémentation |
|-------------|----------------|
| Split temporel 80/20 au 2020-08-30 | `temporal_split()` |
| Train: 103,011 reviews | Données avant split |
| Test: 25,753 reviews | Données après split |

### Insights non encore exploités (opportunités futures)

| Insight | Utilisation potentielle |
|---------|------------------------|
| Paires de co-achats (65 co-achats max) | Modèle de recommandation par association |
| Familles `parent_asin` | Recommander des variantes du même produit |
| Relation longueur texte / rating | Pondérer les reviews longues dans LSA |

---

## 📊 Résumé du flux de travail

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FLUX DE TRAVAIL                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  1. EDA EXPLORATOIRE (exploratoire.ipynb)                          │
│     └─→ Identifier les problèmes de données                        │
│         • Doublons détectés                                         │
│         • Colonne `images` inutile (91% vide)                       │
│         • Types à convertir                                         │
│                                                                     │
│  2. ETL (extract.py → transform.py → load.py)                      │
│     └─→ Nettoyer et préparer les données                           │
│         • Suppression doublons et colonne images                    │
│         • Conversion types                                          │
│         • Feature engineering                                       │
│                                                                     │
│  3. EDA AVANCÉE (analysis.ipynb)                                   │
│     └─→ Analyser pour les modèles de recommandation                │
│         • Stats produits → Baseline                                 │
│         • Analyse textuelle → LSA                                   │
│         • Comportement utilisateurs → k-NN                          │
│         • Split temporel → Évaluation                               │
│                                                                     │
│  4. RECOMMANDATION (src/recommendation/)                           │
│     └─→ Implémenter et évaluer les modèles                         │
│         • baseline.py (Popularité)                                  │
│         • lsa.py (Content-Based)                                    │
│         • knn.py (Collaborative Filtering)                          │
│         • evaluate.py (Métriques)                                   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```
