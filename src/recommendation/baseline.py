"""
Baseline Recommender - Modèle de Popularité
============================================
Recommande les produits les plus populaires.
Sert de référence (baseline) pour comparer les autres modèles.

Score de popularité = n_reviews × avg_rating × (1 + log(helpful_votes + 1))
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path


class BaselineRecommender:
    """
    Modèle de recommandation basé sur la popularité.
    
    Stratégies disponibles:
    - 'popularity': Score combiné (reviews × rating × helpful)
    - 'n_reviews': Nombre de reviews uniquement
    - 'avg_rating': Note moyenne uniquement
    - 'weighted': Bayesian average (évite les produits avec peu de reviews)
    """
    
    def __init__(self, strategy: str = 'popularity'):
        """
        Args:
            strategy: Stratégie de scoring ('popularity', 'n_reviews', 'avg_rating', 'weighted')
        """
        self.strategy = strategy
        self.product_scores: Optional[pd.DataFrame] = None
        self.global_mean: float = 0.0
        self.min_reviews: int = 5
        self.is_fitted: bool = False
        
    def fit(self, df: pd.DataFrame) -> 'BaselineRecommender':
        """
        Calcule les scores de popularité pour chaque produit.
        
        Args:
            df: DataFrame avec colonnes ['asin', 'rating', 'helpful_vote', 'user_id']
            
        Returns:
            self
        """
        print(f"[Baseline] Entraînement avec stratégie '{self.strategy}'...")
        
        # Calculer les statistiques par produit
        product_stats = df.groupby('asin').agg({
            'rating': ['count', 'mean', 'std'],
            'helpful_vote': 'sum',
            'user_id': 'nunique'
        }).reset_index()
        
        product_stats.columns = ['asin', 'n_reviews', 'avg_rating', 'std_rating', 
                                  'total_helpful', 'n_users']
        
        # Moyenne globale pour Bayesian average
        self.global_mean = df['rating'].mean()
        
        # Calculer le score selon la stratégie
        if self.strategy == 'popularity':
            # Score combiné: reviews × rating × log(helpful)
            product_stats['score'] = (
                product_stats['n_reviews'] * 
                product_stats['avg_rating'] * 
                (1 + np.log1p(product_stats['total_helpful']))
            )
            
        elif self.strategy == 'n_reviews':
            product_stats['score'] = product_stats['n_reviews']
            
        elif self.strategy == 'avg_rating':
            product_stats['score'] = product_stats['avg_rating']
            
        elif self.strategy == 'weighted':
            # Bayesian average: évite de sur-scorer les produits avec peu de reviews
            # weighted_rating = (v/(v+m)) × R + (m/(v+m)) × C
            # v = nombre de votes, m = minimum votes requis, R = rating moyen, C = moyenne globale
            m = self.min_reviews
            C = self.global_mean
            v = product_stats['n_reviews']
            R = product_stats['avg_rating']
            
            product_stats['score'] = (v / (v + m)) * R + (m / (v + m)) * C
            
        else:
            raise ValueError(f"Stratégie inconnue: {self.strategy}")
        
        # Trier par score décroissant
        self.product_scores = product_stats.sort_values('score', ascending=False).reset_index(drop=True)
        self.is_fitted = True
        
        print(f"[Baseline] {len(self.product_scores):,} produits scorés")
        print(f"[Baseline] Top produit: {self.product_scores.iloc[0]['asin']} (score: {self.product_scores.iloc[0]['score']:.2f})")
        
        return self
    
    def recommend(self, user_id: str = None, n: int = 10, 
                  exclude_items: List[str] = None) -> List[Dict]:
        """
        Recommande les N produits les plus populaires.
        
        Args:
            user_id: ID utilisateur (ignoré pour baseline, mais garde l'interface)
            n: Nombre de recommandations
            exclude_items: Liste d'ASINs à exclure (produits déjà achetés)
            
        Returns:
            Liste de dictionnaires avec 'asin', 'score', 'rank'
        """
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné. Appelez fit() d'abord.")
        
        candidates = self.product_scores.copy()
        
        # Exclure les produits déjà achetés
        if exclude_items:
            candidates = candidates[~candidates['asin'].isin(exclude_items)]
        
        # Top N
        top_n = candidates.head(n)
        
        recommendations = []
        for rank, (_, row) in enumerate(top_n.iterrows(), 1):
            recommendations.append({
                'asin': row['asin'],
                'score': row['score'],
                'rank': rank,
                'n_reviews': row['n_reviews'],
                'avg_rating': row['avg_rating']
            })
        
        return recommendations
    
    def recommend_batch(self, user_ids: List[str], n: int = 10,
                        user_history: Dict[str, List[str]] = None) -> Dict[str, List[Dict]]:
        """
        Recommandations pour plusieurs utilisateurs.
        
        Args:
            user_ids: Liste d'IDs utilisateurs
            n: Nombre de recommandations par utilisateur
            user_history: Dict {user_id: [liste d'ASINs achetés]}
            
        Returns:
            Dict {user_id: [recommandations]}
        """
        results = {}
        
        for user_id in user_ids:
            exclude = user_history.get(user_id, []) if user_history else None
            results[user_id] = self.recommend(user_id, n, exclude)
        
        return results
    
    def get_top_products(self, n: int = 20) -> pd.DataFrame:
        """Retourne le DataFrame des top N produits."""
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        return self.product_scores.head(n)
    
    def save(self, path: str) -> None:
        """Sauvegarde les scores produits en CSV."""
        if not self.is_fitted:
            raise RuntimeError("Le modèle n'est pas entraîné.")
        
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.product_scores.to_csv(path, index=False)
        print(f"[Baseline] Modèle sauvegardé: {path}")
    
    def load(self, path: str) -> 'BaselineRecommender':
        """Charge les scores produits depuis un CSV."""
        self.product_scores = pd.read_csv(path)
        self.is_fitted = True
        print(f"[Baseline] Modèle chargé: {path}")
        return self


# =============================================================================
# Test rapide
# =============================================================================
if __name__ == "__main__":
    # Charger les données
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "music_clean.csv"
    
    if data_path.exists():
        print(f"Chargement des données: {data_path}")
        df = pd.read_csv(data_path)
        print(f"Dataset: {len(df):,} reviews")
        
        # Entraîner le modèle
        model = BaselineRecommender(strategy='popularity')
        model.fit(df)
        
        # Afficher le top 10
        print("\n" + "=" * 50)
        print("TOP 10 PRODUITS RECOMMANDÉS")
        print("=" * 50)
        
        recommendations = model.recommend(n=10)
        for rec in recommendations:
            print(f"  {rec['rank']}. {rec['asin']} | Score: {rec['score']:.1f} | "
                  f"Reviews: {rec['n_reviews']} | Rating: {rec['avg_rating']:.2f}")
        
        # Sauvegarder
        output_path = Path(__file__).parent.parent.parent / "models" / "baseline_scores.csv"
        model.save(output_path)
    else:
        print(f"Fichier non trouvé: {data_path}")
