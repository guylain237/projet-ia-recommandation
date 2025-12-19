"""
LOAD - Sauvegarde des données transformées
==========================================
Projet #5 - Pipeline ETL
"""

import pandas as pd
from pathlib import Path


# Dossier de sortie
DATA_PROCESSED_DIR = Path(__file__).parent.parent / 'data' / 'processed'


def load(df: pd.DataFrame, dataset_name: str, output_format: str = 'csv') -> Path:
    """
    Sauvegarde les données transformées.
    
    Args:
        df: DataFrame transformé (sortie de transform)
        dataset_name: Nom du dataset
        output_format: Format de sortie ('csv' ou 'parquet')
    
    Returns:
        Chemin du fichier sauvegardé
    """
    print(f"\n{'='*60}")
    print(f"LOAD: Sauvegarde de {dataset_name}")
    print('='*60)
    
    # Créer le dossier si nécessaire
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Définir le chemin de sortie
    if output_format == 'csv':
        output_path = DATA_PROCESSED_DIR / f"{dataset_name}_clean.csv"
        print(f"Sauvegarde en CSV: {output_path}")
        df.to_csv(output_path, index=False)
        
    elif output_format == 'parquet':
        output_path = DATA_PROCESSED_DIR / f"{dataset_name}_clean.parquet"
        print(f"Sauvegarde en Parquet: {output_path}")
        df.to_parquet(output_path, index=False)
        
    else:
        raise ValueError(f"Format inconnu: {output_format}. Choix: 'csv' ou 'parquet'")
    
    # Informations sur le fichier
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    
    print(f"\n✓ Sauvegarde réussie")
    print(f"  Fichier: {output_path.name}")
    print(f"  Taille: {file_size_mb:.2f} MB")
    print(f"  Lignes: {len(df):,}")
    print(f"  Colonnes: {len(df.columns)}")
    
    return output_path


def load_processed(dataset_name: str, file_format: str = 'csv') -> pd.DataFrame:
    """
    Charge un dataset déjà transformé.
    
    Args:
        dataset_name: Nom du dataset
        file_format: Format du fichier ('csv' ou 'parquet')
    
    Returns:
        DataFrame
    """
    if file_format == 'csv':
        filepath = DATA_PROCESSED_DIR / f"{dataset_name}_clean.csv"
        return pd.read_csv(filepath, parse_dates=['timestamp'])
    elif file_format == 'parquet':
        filepath = DATA_PROCESSED_DIR / f"{dataset_name}_clean.parquet"
        return pd.read_parquet(filepath)
    else:
        raise ValueError(f"Format inconnu: {file_format}")


if __name__ == "__main__":
    # Test
    from extract import extract
    from transform import transform
    
    df_raw = extract('music')
    df_clean = transform(df_raw, 'music')
    output_path = load(df_clean, 'music', 'csv')
    print(f"\nFichier créé: {output_path}")
