"""
EXTRACT - Chargement des données brutes
=======================================

"""

import pandas as pd
from pathlib import Path


# Configuration des datasets
DATASETS = {
    'beauty': 'All_Beauty.jsonl',
    'appliances': 'Appliances.jsonl',
    'music': 'Digital_Music.jsonl',
    'software': 'Software.jsonl',
    'health': 'Health_and_Personal_Care.jsonl'
}

DATA_RAW_DIR = Path(__file__).parent.parent / 'data'


def extract(dataset_name: str) -> pd.DataFrame:
    """
    Charge un dataset brut depuis un fichier JSONL.
    
    Args:
        dataset_name: Nom du dataset ('beauty', 'music', 'appliances', 'software', 'health')
    
    Returns:
        DataFrame brut
    """
    print(f"\n{'='*60}")
    print(f"EXTRACT: Chargement de {dataset_name}")
    print('='*60)
    
    # Vérifier que le dataset existe
    if dataset_name not in DATASETS:
        raise ValueError(f"Dataset inconnu: {dataset_name}. Choix possibles: {list(DATASETS.keys())}")
    
    # Construire le chemin du fichier
    filepath = DATA_RAW_DIR / DATASETS[dataset_name]
    
    if not filepath.exists():
        raise FileNotFoundError(f"Fichier non trouvé: {filepath}")
    
    print(f"Fichier: {filepath}")
    print("Chargement en cours...")
    
    # Charger le fichier JSONL
    df = pd.read_json(filepath, lines=True)
    
    print(f"✓ Chargé avec succès")
    print(f"  Lignes: {len(df):,}")
    print(f"  Colonnes: {len(df.columns)}")
    print(f"  Colonnes: {list(df.columns)}")
    
    return df


def extract_all() -> dict:
    """
    Charge tous les datasets disponibles.
    
    Returns:
        Dictionnaire {nom: DataFrame}
    """
    print("\n" + "="*60)
    print("EXTRACT ALL: Chargement de tous les datasets")
    print("="*60)
    
    datasets = {}
    for name in DATASETS.keys():
        try:
            datasets[name] = extract(name)
        except Exception as e:
            print(f"❌ Erreur pour {name}: {e}")
    
    return datasets


if __name__ == "__main__":
    # Test: charger music_data (le plus léger)
    df = extract('music')
    print("\nAperçu:")
    print(df.head())
