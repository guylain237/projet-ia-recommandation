"""
RUN ETL - Script d'exécution du pipeline
========================================
Projet #5 - Pipeline ETL

Exécute le pipeline ETL complet:
1. EXTRACT: Charge les données brutes
2. TRANSFORM: Nettoie et transforme
3. LOAD: Sauvegarde les données transformées

Usage:
    python run_etl.py                    # Exécute sur music (défaut)
    python run_etl.py --dataset beauty   # Exécute sur beauty
    python run_etl.py --all              # Exécute sur tous les datasets
    python run_etl.py --format parquet   # Sauvegarde en parquet
"""

import argparse
from datetime import datetime

from extract import extract, DATASETS
from transform import transform
from load import load


def run_pipeline(dataset_name: str, output_format: str = 'csv') -> dict:
    """
    Exécute le pipeline ETL complet pour un dataset.
    
    Args:
        dataset_name: Nom du dataset
        output_format: 'csv' ou 'parquet'
    
    Returns:
        Dictionnaire avec les résultats
    """
    print("\n" + "=" * 60)
    print(f"PIPELINE ETL - {dataset_name.upper()}")
    print(f"Début: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    start_time = datetime.now()
    
    # 1. EXTRACT
    df_raw = extract(dataset_name)
    
    # 2. TRANSFORM
    df_clean = transform(df_raw, dataset_name)
    
    # 3. LOAD
    output_path = load(df_clean, dataset_name, output_format)
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "=" * 60)
    print("✓ PIPELINE TERMINÉ AVEC SUCCÈS")
    print(f"  Dataset: {dataset_name}")
    print(f"  Fichier: {output_path}")
    print(f"  Durée: {duration:.1f} secondes")
    print(f"  Fin: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    return {
        'dataset': dataset_name,
        'status': 'success',
        'rows': len(df_clean),
        'output_path': str(output_path),
        'duration': duration
    }


def run_all_pipelines(output_format: str = 'csv') -> list:
    """
    Exécute le pipeline ETL pour tous les datasets.
    
    Args:
        output_format: 'csv' ou 'parquet'
    
    Returns:
        Liste des résultats
    """
    print("\n" + "#" * 60)
    print("# EXÉCUTION DU PIPELINE SUR TOUS LES DATASETS")
    print("#" * 60)
    
    results = []
    
    for name in DATASETS.keys():
        try:
            result = run_pipeline(name, output_format)
            results.append(result)
        except Exception as e:
            print(f"\n❌ ERREUR pour {name}: {e}")
            results.append({
                'dataset': name,
                'status': 'error',
                'error': str(e)
            })
    
    # Résumé final
    print("\n" + "#" * 60)
    print("# RÉSUMÉ FINAL")
    print("#" * 60)
    
    success = [r for r in results if r['status'] == 'success']
    errors = [r for r in results if r['status'] == 'error']
    
    print(f"\n✓ Succès: {len(success)}/{len(results)}")
    for r in success:
        print(f"  - {r['dataset']}: {r['rows']:,} lignes ({r['duration']:.1f}s)")
    
    if errors:
        print(f"\n❌ Erreurs: {len(errors)}")
        for r in errors:
            print(f"  - {r['dataset']}: {r['error']}")
    
    return results


def main():
    """Point d'entrée principal."""
    parser = argparse.ArgumentParser(
        description='Pipeline ETL - Projet #5',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples:
  python run_etl.py                    # Exécute sur music (défaut)
  python run_etl.py --dataset beauty   # Exécute sur beauty
  python run_etl.py --all              # Exécute sur tous les datasets
  python run_etl.py --format parquet   # Sauvegarde en parquet
        """
    )
    
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default='music',
        choices=list(DATASETS.keys()),
        help='Dataset à traiter (défaut: music)'
    )
    
    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help='Traiter tous les datasets'
    )
    
    parser.add_argument(
        '--format', '-f',
        type=str,
        default='csv',
        choices=['csv', 'parquet'],
        help='Format de sortie (défaut: csv)'
    )
    
    args = parser.parse_args()
    
    if args.all:
        run_all_pipelines(args.format)
    else:
        run_pipeline(args.dataset, args.format)


if __name__ == "__main__":
    main()
