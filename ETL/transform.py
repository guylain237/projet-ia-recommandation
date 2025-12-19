"""
TRANSFORM - Nettoyage et transformation des données
====================================================
Projet #5 - Pipeline ETL
"""

import pandas as pd
import numpy as np


# Colonnes à supprimer (identifiées dans l'EDA)
COLS_TO_DROP = ['images']


def transform(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """
    Nettoie et transforme les données.
    
    Étapes:
    1. Conversion objets non-hashables
    2. Suppression colonnes inutiles
    3. Suppression doublons
    4. Conversion des types
    5. Nettoyage du texte
    6. Feature Engineering
    
    Args:
        df: DataFrame brut (sortie de extract)
        dataset_name: Nom du dataset
    
    Returns:
        DataFrame transformé
    """
    print(f"\n{'='*60}")
    print(f"TRANSFORM: Nettoyage de {dataset_name}")
    print('='*60)
    
    df = df.copy()
    n_initial = len(df)
    
    # --- Étape 1: Conversion des objets non-hashables ---
    print("\n[1/6] Conversion des objets non-hashables...")
    df = _make_hashable(df)
    print("  ✓ Terminé")
    
    # --- Étape 2: Suppression des colonnes inutiles ---
    print("\n[2/6] Suppression des colonnes inutiles...")
    cols_dropped = [c for c in COLS_TO_DROP if c in df.columns]
    df = df.drop(columns=cols_dropped)
    print(f"  ✓ Colonnes supprimées: {cols_dropped}")
    
    # --- Étape 3: Suppression des doublons ---
    print("\n[3/6] Suppression des doublons...")
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_duplicates = n_before - len(df)
    print(f"  ✓ Doublons supprimés: {n_duplicates:,} ({n_duplicates/n_before*100:.2f}%)")
    
    # --- Étape 4: Conversion des types ---
    print("\n[4/6] Conversion des types...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['rating'] = df['rating'].astype(int)
    df['helpful_vote'] = df['helpful_vote'].astype(int)
    print("  ✓ timestamp → datetime, rating → int, helpful_vote → int")
    
    # --- Étape 5: Nettoyage du texte ---
    print("\n[5/6] Nettoyage du texte...")
    df['title'] = df['title'].fillna('')
    df['text'] = df['text'].fillna('')
    df['content'] = (df['title'] + ' ' + df['text']).str.strip()
    print("  ✓ Colonne 'content' créée (title + text)")
    
    # --- Étape 6: Feature Engineering ---
    print("\n[6/6] Feature Engineering...")
    df['text_length'] = df['text'].str.len()
    df['year'] = df['timestamp'].dt.year
    df['month'] = df['timestamp'].dt.month
    df['category'] = dataset_name
    print("  ✓ Features ajoutées: text_length, year, month, category")
    
    # --- Résumé ---
    _print_summary(df, n_initial)
    
    return df


def _make_hashable(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les colonnes non-hashables (list, dict, ndarray) en tuples."""
    
    def rendre_hashable(obj):
        if isinstance(obj, np.ndarray):
            return tuple(rendre_hashable(e) for e in obj) if obj.size > 0 else tuple()
        if obj is None or (isinstance(obj, float) and np.isnan(obj)):
            return None
        if isinstance(obj, (list, tuple, set)):
            return tuple(rendre_hashable(e) for e in obj)
        if isinstance(obj, dict):
            return tuple(sorted((k, rendre_hashable(v)) for k, v in obj.items()))
        return obj
    
    df_copy = df.copy()
    
    # Détecter les colonnes problématiques
    problematic_cols = [
        c for c in df_copy.columns 
        if df_copy[c].apply(lambda v: isinstance(v, (list, dict, set, np.ndarray))).any()
    ]
    
    for col in problematic_cols:
        df_copy[col] = df_copy[col].apply(rendre_hashable)
    
    return df_copy


def _print_summary(df: pd.DataFrame, n_initial: int):
    """Affiche un résumé de la transformation."""
    print(f"\n{'─'*40}")
    print("RÉSUMÉ TRANSFORMATION:")
    print(f"  Lignes initiales: {n_initial:,}")
    print(f"  Lignes finales: {len(df):,}")
    print(f"  Réduction: {(1 - len(df)/n_initial)*100:.2f}%")
    print(f"  Colonnes: {list(df.columns)}")
    print(f"  Produits uniques: {df['asin'].nunique():,}")
    print(f"  Utilisateurs uniques: {df['user_id'].nunique():,}")
    print(f"  Période: {df['timestamp'].min().date()} → {df['timestamp'].max().date()}")


if __name__ == "__main__":
  
    from extract import extract
    df_raw = extract('music')
    df_clean = transform(df_raw, 'music')
    print("\nAperçu:")
    print(df_clean.head())
