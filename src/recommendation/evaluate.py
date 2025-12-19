"""
Module d'évaluation des modèles de recommandation
=================================================
Métriques implémentées:
- Precision@K
- Recall@K
- NDCG@K (Normalized Discounted Cumulative Gain)
- Hit Rate@K
- MRR (Mean Reciprocal Rank)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from collections import defaultdict


def precision_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    Precision@K: Proportion d'items recommandés qui sont pertinents.
    
    Args:
        recommended: Liste ordonnée des items recommandés
        relevant: Liste des items pertinents (ground truth)
        k: Nombre d'items à considérer
        
    Returns:
        Precision@K (entre 0 et 1)
    """
    if k == 0:
        return 0.0
    
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    
    hits = sum(1 for item in recommended_k if item in relevant_set)
    return hits / k


def recall_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    Recall@K: Proportion d'items pertinents qui sont recommandés.
    
    Args:
        recommended: Liste ordonnée des items recommandés
        relevant: Liste des items pertinents (ground truth)
        k: Nombre d'items à considérer
        
    Returns:
        Recall@K (entre 0 et 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)
    
    hits = len(recommended_k & relevant_set)
    return hits / len(relevant_set)


def ndcg_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    NDCG@K: Normalized Discounted Cumulative Gain.
    Prend en compte la position des items pertinents dans le ranking.
    
    Args:
        recommended: Liste ordonnée des items recommandés
        relevant: Liste des items pertinents (ground truth)
        k: Nombre d'items à considérer
        
    Returns:
        NDCG@K (entre 0 et 1)
    """
    if len(relevant) == 0 or k == 0:
        return 0.0
    
    relevant_set = set(relevant)
    recommended_k = recommended[:k]
    
    # DCG: Discounted Cumulative Gain
    dcg = 0.0
    for i, item in enumerate(recommended_k):
        if item in relevant_set:
            # Relevance = 1 si pertinent, 0 sinon
            dcg += 1.0 / np.log2(i + 2)  # +2 car log2(1) = 0
    
    # IDCG: Ideal DCG (si tous les items pertinents étaient en premier)
    ideal_k = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_k))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def hit_rate_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """
    Hit Rate@K: 1 si au moins un item pertinent est dans le top-K, 0 sinon.
    
    Args:
        recommended: Liste ordonnée des items recommandés
        relevant: Liste des items pertinents (ground truth)
        k: Nombre d'items à considérer
        
    Returns:
        1.0 ou 0.0
    """
    recommended_k = set(recommended[:k])
    relevant_set = set(relevant)
    
    return 1.0 if len(recommended_k & relevant_set) > 0 else 0.0


def mrr(recommended: List[str], relevant: List[str]) -> float:
    """
    MRR: Mean Reciprocal Rank.
    1/position du premier item pertinent.
    
    Args:
        recommended: Liste ordonnée des items recommandés
        relevant: Liste des items pertinents (ground truth)
        
    Returns:
        Reciprocal Rank (entre 0 et 1)
    """
    relevant_set = set(relevant)
    
    for i, item in enumerate(recommended):
        if item in relevant_set:
            return 1.0 / (i + 1)
    
    return 0.0


class RecommenderEvaluator:
    """
    Évaluateur de modèles de recommandation.
    
    Effectue un split temporel et calcule les métriques sur l'ensemble de test.
    """
    
    def __init__(self, k_values: List[int] = [5, 10, 20]):
        """
        Args:
            k_values: Liste des valeurs de K pour les métriques @K
        """
        self.k_values = k_values
        self.results: Dict = {}
        
    def temporal_split(self, df: pd.DataFrame, 
                       train_ratio: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split temporel des données.
        
        Args:
            df: DataFrame avec colonne 'timestamp'
            train_ratio: Proportion pour l'entraînement
            
        Returns:
            (train_df, test_df)
        """
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        split_date = df['timestamp'].quantile(train_ratio)
        
        train_df = df[df['timestamp'] < split_date].copy()
        test_df = df[df['timestamp'] >= split_date].copy()
        
        print(f"[Evaluator] Split temporel: {split_date.date()}")
        print(f"[Evaluator] Train: {len(train_df):,} reviews ({train_ratio*100:.0f}%)")
        print(f"[Evaluator] Test: {len(test_df):,} reviews ({(1-train_ratio)*100:.0f}%)")
        
        return train_df, test_df
    
    def get_user_history(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Construit l'historique d'achats par utilisateur.
        
        Args:
            df: DataFrame avec colonnes ['user_id', 'asin']
            
        Returns:
            Dict {user_id: [liste d'ASINs]}
        """
        history = defaultdict(list)
        for _, row in df.iterrows():
            history[row['user_id']].append(row['asin'])
        return dict(history)
    
    def evaluate(self, model, train_df: pd.DataFrame, test_df: pd.DataFrame,
                 min_test_interactions: int = 1) -> Dict:
        """
        Évalue un modèle de recommandation.
        
        Args:
            model: Modèle avec méthodes fit() et recommend()
            train_df: Données d'entraînement
            test_df: Données de test
            min_test_interactions: Minimum d'interactions dans le test pour évaluer un user
            
        Returns:
            Dict avec les métriques moyennes
        """
        print(f"\n[Evaluator] Évaluation du modèle...")
        
        # Entraîner le modèle sur train
        model.fit(train_df)
        
        # Historique train (à exclure des recommandations)
        train_history = self.get_user_history(train_df)
        
        # Ground truth: ce que les utilisateurs ont acheté dans le test
        test_history = self.get_user_history(test_df)
        
        # Filtrer les utilisateurs avec assez d'interactions dans le test
        test_users = [u for u, items in test_history.items() 
                      if len(items) >= min_test_interactions]
        
        print(f"[Evaluator] Utilisateurs à évaluer: {len(test_users):,}")
        
        # Calculer les métriques pour chaque utilisateur
        metrics = {f'precision@{k}': [] for k in self.k_values}
        metrics.update({f'recall@{k}': [] for k in self.k_values})
        metrics.update({f'ndcg@{k}': [] for k in self.k_values})
        metrics.update({f'hit_rate@{k}': [] for k in self.k_values})
        metrics['mrr'] = []
        
        max_k = max(self.k_values)
        
        # Vérifier si le modèle a besoin de l'historique (LSA)
        needs_history = hasattr(model, 'recommend_for_evaluation')
        
        for user_id in test_users:
            # Items à exclure (déjà achetés dans train)
            exclude = train_history.get(user_id, [])
            
            # Recommandations (interface différente selon le modèle)
            if needs_history:
                recs = model.recommend_for_evaluation(user_id, max_k, exclude, train_history)
            else:
                recs = model.recommend(user_id=user_id, n=max_k, exclude_items=exclude)
            recommended = [r['asin'] for r in recs]
            
            # Ground truth
            relevant = test_history[user_id]
            
            # Calculer les métriques
            for k in self.k_values:
                metrics[f'precision@{k}'].append(precision_at_k(recommended, relevant, k))
                metrics[f'recall@{k}'].append(recall_at_k(recommended, relevant, k))
                metrics[f'ndcg@{k}'].append(ndcg_at_k(recommended, relevant, k))
                metrics[f'hit_rate@{k}'].append(hit_rate_at_k(recommended, relevant, k))
            
            metrics['mrr'].append(mrr(recommended, relevant))
        
        # Moyennes
        results = {metric: np.mean(values) for metric, values in metrics.items()}
        results['n_users_evaluated'] = len(test_users)
        
        self.results = results
        
        # Afficher les résultats
        print("\n" + "=" * 50)
        print("RÉSULTATS DE L'ÉVALUATION")
        print("=" * 50)
        
        for k in self.k_values:
            print(f"\n@{k}:")
            print(f"  Precision: {results[f'precision@{k}']:.4f}")
            print(f"  Recall:    {results[f'recall@{k}']:.4f}")
            print(f"  NDCG:      {results[f'ndcg@{k}']:.4f}")
            print(f"  Hit Rate:  {results[f'hit_rate@{k}']:.4f}")
        
        print(f"\nMRR: {results['mrr']:.4f}")
        print(f"Utilisateurs évalués: {results['n_users_evaluated']:,}")
        
        return results
    
    def compare_models(self, models: Dict, train_df: pd.DataFrame, 
                       test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compare plusieurs modèles.
        
        Args:
            models: Dict {nom: modèle}
            train_df: Données d'entraînement
            test_df: Données de test
            
        Returns:
            DataFrame de comparaison
        """
        all_results = []
        
        for name, model in models.items():
            print(f"\n{'='*60}")
            print(f"Évaluation: {name}")
            print('='*60)
            
            results = self.evaluate(model, train_df, test_df)
            results['model'] = name
            all_results.append(results)
        
        comparison_df = pd.DataFrame(all_results)
        comparison_df = comparison_df.set_index('model')
        
        print("\n" + "=" * 60)
        print("COMPARAISON DES MODÈLES")
        print("=" * 60)
        print(comparison_df.to_string())
        
        return comparison_df


# =============================================================================
# Test rapide
# =============================================================================
if __name__ == "__main__":
    from baseline import BaselineRecommender
    from pathlib import Path
    
    # Charger les données
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / "music_clean.csv"
    
    if data_path.exists():
        print(f"Chargement des données: {data_path}")
        df = pd.read_csv(data_path)
        print(f"Dataset: {len(df):,} reviews")
        
        # Évaluer le modèle Baseline
        evaluator = RecommenderEvaluator(k_values=[5, 10, 20])
        train_df, test_df = evaluator.temporal_split(df, train_ratio=0.8)
        
        model = BaselineRecommender(strategy='popularity')
        results = evaluator.evaluate(model, train_df, test_df)
    else:
        print(f"Fichier non trouvé: {data_path}")
