"""
LSA Recommender - Modèle Content-Based
======================================
Utilise TF-IDF + TruncatedSVD (Latent Semantic Analysis) pour
recommander des produits similaires basés sur le contenu textuel.

Pipeline:
1. TF-IDF sur le texte des reviews (title + text)
2. TruncatedSVD pour réduction dimensionnelle
3. Similarité cosinus pour trouver les produits similaires
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix


class LSARecommender:
    """
    Modèle de recommandation Content-Based avec LSA.
    
    Recommande des produits similaires basés sur:
    - Le contenu textuel des reviews agrégées par produit
    - La similarité dans l'espace latent (SVD)
    """
    
    def __init__(self, n_components: int = 100, max_features: int = 10000,
                 min_df: int = 5, max_df: float = 0.95):
        """
        Args:
            n_components: Nombre de composantes SVD (dimensions latentes)
            max_features: Nombre max de features TF-IDF
            min_df: Fréquence minimale des termes
            max_df: Fréquence maximale des termes (filtre les mots trop communs)
        """
        self.n_components = n_components
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.product_vectors: Optional[np.ndarray] = None
        self.product_ids: Optional[List[str]] = None
        self.product_to_idx: Optional[Dict[str, int]] = None
        # Note: On ne pré-calcule plus la matrice de similarité (trop grande en mémoire)
        # La similarité est calculée à la volée
        
        self.is_fitted: bool = False
        
    def _aggregate_product_text(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrège le texte des reviews par produit.
        
        Args:
            df: DataFrame avec colonnes ['asin', 'title', 'text']
            
        Returns:
            DataFrame avec colonnes ['asin', 'combined_text', 'n_reviews', 'avg_rating']
        """
        print("[LSA] Agrégation du texte par produit...")
        
        # Combiner title et text
        df = df.copy()
        df['combined'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
        
        # Agréger par produit
        product_text = df.groupby('asin').agg({
            'combined': ' '.join,
            'rating': ['count', 'mean']
        }).reset_index()
        
        product_text.columns = ['asin', 'combined_text', 'n_reviews', 'avg_rating']
        
        print(f"[LSA] {len(product_text):,} produits avec texte agrégé")
        
        return product_text
    
    def fit(self, df: pd.DataFrame) -> 'LSARecommender':
        """
        Entraîne le modèle LSA.
        
        Args:
            df: DataFrame avec colonnes ['asin', 'title', 'text', 'rating']
            
        Returns:
            self
        """
        print(f"[LSA] Entraînement (n_components={self.n_components}, max_features={self.max_features})...")
        
        # 1. Agréger le texte par produit
        product_text = self._aggregate_product_text(df)
        
        # 2. TF-IDF
        print("[LSA] Vectorisation TF-IDF...")
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words='english',
            ngram_range=(1, 2),  # Unigrams et bigrams
            dtype=np.float32
        )
        
        tfidf_matrix = self.vectorizer.fit_transform(product_text['combined_text'])
        print(f"[LSA] Matrice TF-IDF: {tfidf_matrix.shape}")
        
        # 3. SVD (réduction dimensionnelle)
        print(f"[LSA] Réduction SVD ({tfidf_matrix.shape[1]} → {self.n_components} dimensions)...")
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=42)
        self.product_vectors = self.svd.fit_transform(tfidf_matrix)
        
        explained_var = self.svd.explained_variance_ratio_.sum()
        print(f"[LSA] Variance expliquée: {explained_var*100:.1f}%")
        
        # 4. Stocker les mappings
        self.product_ids = product_text['asin'].tolist()
        self.product_to_idx = {asin: idx for idx, asin in enumerate(self.product_ids)}
        
        # Note: On ne pré-calcule PAS la matrice de similarité (70k x 70k = 18 GB!)
        # La similarité est calculée à la volée pour chaque requête
        
        self.is_fitted = True
        print(f"[LSA] Modèle entraîné avec {len(self.product_ids):,} produits")
        
        return self
    
    def get_similar_products(self, asin: str, n: int = 10, 
                             exclude_self: bool = True) -> List[Dict]:
        """
        Trouve les produits les plus similaires à un produit donné.
        
        Args:
            asin: ID du produit de référence
            n: Nombre de produits similaires à retourner
            exclude_self: Exclure le produit lui-même
            
        Returns:
            Liste de dictionnaires avec 'asin', 'similarity', 'rank'
        """
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné. Appelez fit() d'abord.")
        
        if asin not in self.product_to_idx:
            return []  # Produit inconnu
        
        idx = self.product_to_idx[asin]
        # Calculer la similarité à la volée (évite de stocker 18 GB en mémoire)
        product_vector = self.product_vectors[idx].reshape(1, -1)
        similarities = cosine_similarity(product_vector, self.product_vectors)[0]
        
        # Trier par similarité décroissante
        similar_indices = np.argsort(similarities)[::-1]
        
        results = []
        rank = 1
        for sim_idx in similar_indices:
            if exclude_self and sim_idx == idx:
                continue
            
            results.append({
                'asin': self.product_ids[sim_idx],
                'similarity': float(similarities[sim_idx]),
                'rank': rank
            })
            rank += 1
            
            if len(results) >= n:
                break
        
        return results
    
    def recommend(self, user_id: str = None, n: int = 10,
                  exclude_items: List[str] = None,
                  user_history: List[str] = None) -> List[Dict]:
        """
        Recommande des produits pour un utilisateur.
        
        Stratégie: Trouve les produits similaires aux produits de l'historique
        de l'utilisateur et agrège les scores.
        
        Args:
            user_id: ID utilisateur (utilisé pour récupérer l'historique si non fourni)
            n: Nombre de recommandations
            exclude_items: Items à exclure (déjà achetés)
            user_history: Liste des ASINs achetés par l'utilisateur
            
        Returns:
            Liste de recommandations
        """
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné. Appelez fit() d'abord.")
        
        # Si pas d'historique, retourner une liste vide (cold start)
        if not user_history:
            return []
        
        exclude_set = set(exclude_items) if exclude_items else set()
        exclude_set.update(user_history)  # Exclure aussi l'historique
        
        # Agréger les similarités pour tous les produits de l'historique
        aggregated_scores = np.zeros(len(self.product_ids))
        valid_history = [asin for asin in user_history if asin in self.product_to_idx]
        
        if not valid_history:
            return []  # Aucun produit connu dans l'historique
        
        for asin in valid_history:
            idx = self.product_to_idx[asin]
            # Calculer la similarité à la volée
            product_vector = self.product_vectors[idx].reshape(1, -1)
            similarities = cosine_similarity(product_vector, self.product_vectors)[0]
            aggregated_scores += similarities
        
        # Normaliser par le nombre de produits dans l'historique
        aggregated_scores /= len(valid_history)
        
        # Trier et filtrer
        sorted_indices = np.argsort(aggregated_scores)[::-1]
        
        results = []
        rank = 1
        for idx in sorted_indices:
            asin = self.product_ids[idx]
            if asin in exclude_set:
                continue
            
            results.append({
                'asin': asin,
                'score': float(aggregated_scores[idx]),
                'rank': rank
            })
            rank += 1
            
            if len(results) >= n:
                break
        
        return results
    
    def recommend_for_evaluation(self, user_id: str, n: int, 
                                  exclude_items: List[str],
                                  train_history: Dict[str, List[str]]) -> List[Dict]:
        """
        Interface pour l'évaluation (compatible avec evaluate.py).
        
        Args:
            user_id: ID utilisateur
            n: Nombre de recommandations
            exclude_items: Items à exclure
            train_history: Dict {user_id: [ASINs]} de l'historique d'entraînement
            
        Returns:
            Liste de recommandations
        """
        user_history = train_history.get(user_id, [])
        return self.recommend(user_id, n, exclude_items, user_history)
    
    def save(self, path: str) -> None:
        """Sauvegarde le modèle complet."""
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'n_components': self.n_components,
            'max_features': self.max_features,
            'min_df': self.min_df,
            'max_df': self.max_df,
            'vectorizer': self.vectorizer,
            'svd': self.svd,
            'product_vectors': self.product_vectors,
            'product_ids': self.product_ids,
            'product_to_idx': self.product_to_idx
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"[LSA] Modèle sauvegardé: {path}")
    
    def load(self, path: str) -> 'LSARecommender':
        """Charge un modèle sauvegardé."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.n_components = model_data['n_components']
        self.max_features = model_data['max_features']
        self.min_df = model_data['min_df']
        self.max_df = model_data['max_df']
        self.vectorizer = model_data['vectorizer']
        self.svd = model_data['svd']
        self.product_vectors = model_data['product_vectors']
        self.product_ids = model_data['product_ids']
        self.product_to_idx = model_data['product_to_idx']
        self.is_fitted = True
        
        print(f"[LSA] Modèle chargé: {path}")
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
        
        # Entraîner le modèle
        model = LSARecommender(n_components=100, max_features=10000)
        model.fit(df)
        
        # Test: produits similaires
        test_asin = df['asin'].value_counts().index[0]  # Produit le plus reviewé
        print(f"\n{'='*50}")
        print(f"PRODUITS SIMILAIRES À {test_asin}")
        print("=" * 50)
        
        similar = model.get_similar_products(test_asin, n=10)
        for item in similar:
            print(f"  {item['rank']}. {item['asin']} | Similarité: {item['similarity']:.4f}")
        
        # Sauvegarder
        output_path = Path(__file__).parent.parent.parent / "models" / "lsa_model.pkl"
        model.save(output_path)
    else:
        print(f"Fichier non trouvé: {data_path}")
