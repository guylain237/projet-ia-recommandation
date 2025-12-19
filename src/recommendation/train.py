"""
Script d'entraînement et d'évaluation des modèles
=================================================
Usage:
    python train.py                      # Entraîne et évalue le Baseline
    python train.py --model baseline     # Spécifie le modèle
    python train.py --compare            # Compare tous les modèles disponibles
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Ajouter le chemin parent pour les imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.recommendation.baseline import BaselineRecommender
from src.recommendation.lsa import LSARecommender
from src.recommendation.knn import KNNRecommender
from src.recommendation.evaluate import RecommenderEvaluator


def load_data(dataset: str = 'music') -> pd.DataFrame:
    """Charge les données nettoyées."""
    data_path = Path(__file__).parent.parent.parent / "data" / "processed" / f"{dataset}_clean.csv"
    
    if not data_path.exists():
        raise FileNotFoundError(f"Fichier non trouvé: {data_path}")
    
    print(f"Chargement: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset: {len(df):,} reviews, {df['asin'].nunique():,} produits, {df['user_id'].nunique():,} utilisateurs")
    
    return df


def train_baseline(df: pd.DataFrame, strategy: str = 'popularity') -> BaselineRecommender:
    """Entraîne le modèle Baseline."""
    model = BaselineRecommender(strategy=strategy)
    model.fit(df)
    return model


def evaluate_model(model, df: pd.DataFrame, k_values: list = [5, 10, 20]) -> dict:
    """Évalue un modèle avec split temporel."""
    evaluator = RecommenderEvaluator(k_values=k_values)
    train_df, test_df = evaluator.temporal_split(df, train_ratio=0.8)
    results = evaluator.evaluate(model, train_df, test_df)
    return results


def compare_baseline_strategies(df: pd.DataFrame) -> pd.DataFrame:
    """Compare les différentes stratégies du Baseline."""
    evaluator = RecommenderEvaluator(k_values=[5, 10, 20])
    train_df, test_df = evaluator.temporal_split(df, train_ratio=0.8)
    
    models = {
        'Baseline (popularity)': BaselineRecommender(strategy='popularity'),
        'Baseline (n_reviews)': BaselineRecommender(strategy='n_reviews'),
        'Baseline (avg_rating)': BaselineRecommender(strategy='avg_rating'),
        'Baseline (weighted)': BaselineRecommender(strategy='weighted'),
    }
    
    comparison = evaluator.compare_models(models, train_df, test_df)
    return comparison


def main():
    parser = argparse.ArgumentParser(description='Entraînement des modèles de recommandation')
    
    parser.add_argument('--model', '-m', type=str, default='baseline',
                        choices=['baseline', 'lsa', 'knn', 'all'],
                        help='Modèle à entraîner (défaut: baseline)')
    
    parser.add_argument('--dataset', '-d', type=str, default='music',
                        help='Dataset à utiliser (défaut: music)')
    
    parser.add_argument('--strategy', '-s', type=str, default='popularity',
                        choices=['popularity', 'n_reviews', 'avg_rating', 'weighted'],
                        help='Stratégie pour le Baseline (défaut: popularity)')
    
    parser.add_argument('--compare', '-c', action='store_true',
                        help='Comparer les stratégies du Baseline')
    
    parser.add_argument('--n_components', type=int, default=100,
                        help='Nombre de composantes SVD pour LSA (défaut: 100)')
    
    parser.add_argument('--max_features', type=int, default=10000,
                        help='Nombre max de features TF-IDF pour LSA (défaut: 10000)')
    
    parser.add_argument('--k', type=int, default=20,
                        help='Nombre de voisins pour k-NN (défaut: 20)')
    
    parser.add_argument('--knn_mode', type=str, default='item',
                        choices=['user', 'item'],
                        help='Mode k-NN: user ou item (défaut: item)')
    
    parser.add_argument('--min_interactions', type=int, default=2,
                        help='Minimum d\'interactions pour k-NN (défaut: 2)')
    
    parser.add_argument('--save', action='store_true',
                        help='Sauvegarder le modèle entraîné')
    
    args = parser.parse_args()
    
    # Charger les données
    df = load_data(args.dataset)
    
    if args.compare:
        # Comparer les stratégies
        print("\n" + "#" * 60)
        print("# COMPARAISON DES STRATÉGIES BASELINE")
        print("#" * 60)
        comparison = compare_baseline_strategies(df)
        
        # Sauvegarder la comparaison
        output_path = Path(__file__).parent.parent.parent / "outputs" / "baseline_comparison.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(output_path)
        print(f"\nComparaison sauvegardée: {output_path}")
        
    elif args.model == 'baseline':
        # Entraîner et évaluer le Baseline
        print("\n" + "#" * 60)
        print(f"# BASELINE - Stratégie: {args.strategy}")
        print("#" * 60)
        
        model = BaselineRecommender(strategy=args.strategy)
        results = evaluate_model(model, df)
        
        if args.save:
            output_path = Path(__file__).parent.parent.parent / "models" / f"baseline_{args.strategy}.csv"
            model.save(output_path)
            
    elif args.model == 'lsa':
        # Entraîner et évaluer le LSA
        print("\n" + "#" * 60)
        print(f"# LSA - Content-Based (n_components={args.n_components})")
        print("#" * 60)
        
        model = LSARecommender(n_components=args.n_components, max_features=args.max_features)
        results = evaluate_model(model, df)
        
        if args.save:
            output_path = Path(__file__).parent.parent.parent / "models" / "lsa_model.pkl"
            model.save(output_path)
        
    elif args.model == 'knn':
        # Entraîner et évaluer le k-NN
        print("\n" + "#" * 60)
        print(f"# k-NN - Collaborative Filtering (k={args.k}, mode={args.knn_mode})")
        print("#" * 60)
        
        model = KNNRecommender(k=args.k, mode=args.knn_mode, min_interactions=args.min_interactions)
        results = evaluate_model(model, df)
        
        if args.save:
            output_path = Path(__file__).parent.parent.parent / "models" / f"knn_{args.knn_mode}_model.pkl"
            model.save(output_path)
        
    else:
        print("❌ Option non reconnue")


if __name__ == "__main__":
    main()
