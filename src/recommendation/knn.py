"""
k-NN Recommender - Collaborative Filtering
==========================================
Utilise k-Nearest Neighbors pour recommander des produits basés sur
la similarité entre utilisateurs (User-Based) ou items (Item-Based).

Pipeline:
1. Construire la matrice User-Item (sparse)
2. Calculer les similarités (cosinus)
3. Recommander basé sur les k plus proches voisins
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import pickle
from collections import defaultdict

from scipy.sparse import csr_matrix, lil_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


class KNNRecommender:
    """
    Modèle de recommandation Collaborative Filtering avec k-NN.
    
    Deux modes disponibles:
    - 'user': User-Based CF (similarité entre utilisateurs)
    - 'item': Item-Based CF (similarité entre produits)
    """
    
    def __init__(self, k: int = 20, mode: str = 'item', 
                 min_interactions: int = 2, metric: str = 'cosine'):
        """
        Args:
            k: Nombre de voisins à considérer
            mode: 'user' ou 'item'
            min_interactions: Minimum d'interactions pour inclure un user/item
            metric: Métrique de distance ('cosine', 'euclidean')
        """
        self.k = k
        self.mode = mode
        self.min_interactions = min_interactions
        self.metric = metric
        
        self.user_item_matrix: Optional[csr_matrix] = None
        self.knn_model: Optional[NearestNeighbors] = None
        
        # Mappings
        self.user_to_idx: Optional[Dict[str, int]] = None
        self.idx_to_user: Optional[Dict[int, str]] = None
        self.item_to_idx: Optional[Dict[str, int]] = None
        self.idx_to_item: Optional[Dict[int, str]] = None
        
        # Stats
        self.user_means: Optional[np.ndarray] = None
        self.item_popularity: Optional[np.ndarray] = None
        
        self.is_fitted: bool = False
        
    def _build_user_item_matrix(self, df: pd.DataFrame) -> Tuple[csr_matrix, Dict, Dict]:
        """
        Construit la matrice User-Item sparse.
        
        Args:
            df: DataFrame avec colonnes ['user_id', 'asin', 'rating']
            
        Returns:
            (matrice sparse, user_to_idx, item_to_idx)
        """
        print("[k-NN] Construction de la matrice User-Item...")
        
        # Filtrer les utilisateurs/items avec peu d'interactions
        user_counts = df['user_id'].value_counts()
        item_counts = df['asin'].value_counts()
        
        valid_users = user_counts[user_counts >= self.min_interactions].index
        valid_items = item_counts[item_counts >= self.min_interactions].index
        
        df_filtered = df[df['user_id'].isin(valid_users) & df['asin'].isin(valid_items)]
        
        print(f"[k-NN] Après filtrage (min_interactions={self.min_interactions}):")
        print(f"       Users: {len(valid_users):,} | Items: {len(valid_items):,} | Interactions: {len(df_filtered):,}")
        
        # Créer les mappings
        users = df_filtered['user_id'].unique()
        items = df_filtered['asin'].unique()
        
        user_to_idx = {u: i for i, u in enumerate(users)}
        item_to_idx = {item: i for i, item in enumerate(items)}
        
        # Construire la matrice sparse
        n_users = len(users)
        n_items = len(items)
        
        row_indices = df_filtered['user_id'].map(user_to_idx).values
        col_indices = df_filtered['asin'].map(item_to_idx).values
        ratings = df_filtered['rating'].values
        
        matrix = csr_matrix((ratings, (row_indices, col_indices)), 
                           shape=(n_users, n_items), dtype=np.float32)
        
        print(f"[k-NN] Matrice: {n_users:,} users × {n_items:,} items")
        print(f"[k-NN] Sparsité: {100 * (1 - matrix.nnz / (n_users * n_items)):.2f}%")
        
        return matrix, user_to_idx, item_to_idx
    
    def fit(self, df: pd.DataFrame) -> 'KNNRecommender':
        """
        Entraîne le modèle k-NN.
        
        Args:
            df: DataFrame avec colonnes ['user_id', 'asin', 'rating']
            
        Returns:
            self
        """
        print(f"[k-NN] Entraînement (mode={self.mode}, k={self.k})...")
        
        # 1. Construire la matrice User-Item
        self.user_item_matrix, self.user_to_idx, self.item_to_idx = \
            self._build_user_item_matrix(df)
        
        # Mappings inverses
        self.idx_to_user = {i: u for u, i in self.user_to_idx.items()}
        self.idx_to_item = {i: item for item, i in self.item_to_idx.items()}
        
        # 2. Calculer les moyennes par utilisateur (pour centrer les ratings)
        user_sums = np.array(self.user_item_matrix.sum(axis=1)).flatten()
        user_counts = np.array((self.user_item_matrix > 0).sum(axis=1)).flatten()
        self.user_means = np.divide(user_sums, user_counts, 
                                    out=np.zeros_like(user_sums), 
                                    where=user_counts != 0)
        
        # 3. Calculer la popularité des items
        self.item_popularity = np.array((self.user_item_matrix > 0).sum(axis=0)).flatten()
        
        # 4. Entraîner le modèle k-NN
        if self.mode == 'item':
            # Item-Based: similarité entre items (transposer la matrice)
            matrix_for_knn = normalize(self.user_item_matrix.T, axis=1)
        else:
            # User-Based: similarité entre users
            matrix_for_knn = normalize(self.user_item_matrix, axis=1)
        
        print(f"[k-NN] Entraînement du modèle k-NN...")
        self.knn_model = NearestNeighbors(n_neighbors=min(self.k + 1, matrix_for_knn.shape[0]),
                                          metric=self.metric, algorithm='brute')
        self.knn_model.fit(matrix_for_knn)
        
        self.is_fitted = True
        print(f"[k-NN] Modèle entraîné")
        
        return self
    
    def _get_similar_items(self, item_idx: int, n: int = 10) -> List[Tuple[int, float]]:
        """Trouve les items similaires à un item donné."""
        if self.mode != 'item':
            raise ValueError("Cette méthode nécessite mode='item'")
        
        item_vector = normalize(self.user_item_matrix.T[item_idx].toarray())
        distances, indices = self.knn_model.kneighbors(item_vector, n_neighbors=n + 1)
        
        # Exclure l'item lui-même et convertir distance en similarité
        similar = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != item_idx:
                similarity = 1 - dist if self.metric == 'cosine' else 1 / (1 + dist)
                similar.append((idx, similarity))
        
        return similar[:n]
    
    def _get_similar_users(self, user_idx: int, n: int = 10) -> List[Tuple[int, float]]:
        """Trouve les utilisateurs similaires à un utilisateur donné."""
        if self.mode != 'user':
            raise ValueError("Cette méthode nécessite mode='user'")
        
        user_vector = normalize(self.user_item_matrix[user_idx].toarray())
        distances, indices = self.knn_model.kneighbors(user_vector, n_neighbors=n + 1)
        
        similar = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != user_idx:
                similarity = 1 - dist if self.metric == 'cosine' else 1 / (1 + dist)
                similar.append((idx, similarity))
        
        return similar[:n]
    
    def recommend(self, user_id: str = None, n: int = 10,
                  exclude_items: List[str] = None) -> List[Dict]:
        """
        Recommande des produits pour un utilisateur.
        
        Args:
            user_id: ID de l'utilisateur
            n: Nombre de recommandations
            exclude_items: Items à exclure
            
        Returns:
            Liste de recommandations
        """
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné. Appelez fit() d'abord.")
        
        # Utilisateur inconnu → cold start
        if user_id not in self.user_to_idx:
            return []
        
        user_idx = self.user_to_idx[user_id]
        exclude_set = set()
        if exclude_items:
            exclude_set = {self.item_to_idx[i] for i in exclude_items if i in self.item_to_idx}
        
        # Items déjà notés par l'utilisateur
        user_ratings = self.user_item_matrix[user_idx].toarray().flatten()
        rated_items = set(np.where(user_ratings > 0)[0])
        exclude_set.update(rated_items)
        
        # Calculer les scores de recommandation
        scores = np.zeros(len(self.idx_to_item))
        
        if self.mode == 'item':
            # Item-Based: pour chaque item noté, trouver les items similaires
            for item_idx in rated_items:
                rating = user_ratings[item_idx]
                similar_items = self._get_similar_items(item_idx, self.k)
                
                for sim_idx, similarity in similar_items:
                    if sim_idx not in exclude_set:
                        scores[sim_idx] += similarity * rating
        else:
            # User-Based: trouver les utilisateurs similaires et leurs ratings
            similar_users = self._get_similar_users(user_idx, self.k)
            
            for sim_user_idx, similarity in similar_users:
                sim_user_ratings = self.user_item_matrix[sim_user_idx].toarray().flatten()
                for item_idx, rating in enumerate(sim_user_ratings):
                    if rating > 0 and item_idx not in exclude_set:
                        scores[item_idx] += similarity * rating
        
        # Trier par score décroissant
        top_indices = np.argsort(scores)[::-1]
        
        results = []
        rank = 1
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            if idx in exclude_set:
                continue
            
            results.append({
                'asin': self.idx_to_item[idx],
                'score': float(scores[idx]),
                'rank': rank
            })
            rank += 1
            
            if len(results) >= n:
                break
        
        return results
    
    def recommend_for_evaluation(self, user_id: str, n: int,
                                  exclude_items: List[str],
                                  train_history: Dict[str, List[str]]) -> List[Dict]:
        """Interface pour l'évaluation (compatible avec evaluate.py)."""
        return self.recommend(user_id, n, exclude_items)
    
    def save(self, path: str) -> None:
        """Sauvegarde le modèle."""
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'k': self.k,
            'mode': self.mode,
            'min_interactions': self.min_interactions,
            'metric': self.metric,
            'user_item_matrix': self.user_item_matrix,
            'knn_model': self.knn_model,
            'user_to_idx': self.user_to_idx,
            'idx_to_user': self.idx_to_user,
            'item_to_idx': self.item_to_idx,
            'idx_to_item': self.idx_to_item,
            'user_means': self.user_means,
            'item_popularity': self.item_popularity
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"[k-NN] Modèle sauvegardé: {path}")
    
    def load(self, path: str) -> 'KNNRecommender':
        """Charge un modèle sauvegardé."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.k = model_data['k']
        self.mode = model_data['mode']
        self.min_interactions = model_data['min_interactions']
        self.metric = model_data['metric']
        self.user_item_matrix = model_data['user_item_matrix']
        self.knn_model = model_data['knn_model']
        self.user_to_idx = model_data['user_to_idx']
        self.idx_to_user = model_data['idx_to_user']
        self.item_to_idx = model_data['item_to_idx']
        self.idx_to_item = model_data['idx_to_item']
        self.user_means = model_data['user_means']
        self.item_popularity = model_data['item_popularity']
        self.is_fitted = True
        
        print(f"[k-NN] Modèle chargé: {path}")
        return self


# =============================================================================
# Test rapide
# =============================================================================
if __name__ == "__main__":
    from pathlib import Path
    
    # Charger les données
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "music_clean.csv"
    
    if data_path.exists():
        print(f"Chargement des données: {data_path}")
        df = pd.read_csv(data_path)
        print(f"Dataset: {len(df):,} reviews")
        
        # Entraîner le modèle Item-Based
        model = KNNRecommender(k=20, mode='item', min_interactions=2)
        model.fit(df)
        
        # Test: recommandations pour un utilisateur actif
        active_users = df.groupby('user_id').size()
        test_user = active_users[active_users >= 5].index[0]
        
        print(f"\n{'='*50}")
        print(f"RECOMMANDATIONS POUR {test_user[:30]}...")
        print("=" * 50)
        
        recs = model.recommend(test_user, n=10)
        for rec in recs:
            print(f"  {rec['rank']}. {rec['asin']} | Score: {rec['score']:.4f}")
        
        # Sauvegarder
        output_path = Path(__file__).parent.parent.parent / "models" / "knn_model.pkl"
        model.save(output_path)
    else:
        print(f"Fichier non trouvé: {data_path}")
