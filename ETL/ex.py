import pandas as pd
import numpy as np

def advanced_describe(df, name="Dataset"):
    print("="*80)
    print(f"📊 RAPPORT QUALITÉ DES DONNÉES : {name}")
    print("="*80)

    # -------------------------------------------------------------------------
    # 1) APERÇU GLOBAL
    # -------------------------------------------------------------------------
    print("\n## 1. Aperçu général")
    print(df.info())
    print("\nTaille :", df.shape)

    # -------------------------------------------------------------------------
    # 2) VALEURS MANQUANTES
    # -------------------------------------------------------------------------
    print("\n## 2. Valeurs manquantes (top 10)")
    missing = df.isna().sum().sort_values(ascending=False)
    print(missing[missing > 0].head(10) if missing.sum() > 0 else "Aucune valeur manquante")

    # -------------------------------------------------------------------------
    # 3) STATISTIQUES GLOBALES (describe)
    # -------------------------------------------------------------------------
    print("\n## 3. Statistiques générales")
    print(df.describe(include="all").T)

    # -------------------------------------------------------------------------
    # 4) COLONNES QUASI-VIDES
    # -------------------------------------------------------------------------
    print("\n## 4. Colonnes quasi vides (<5% valeurs non nulles)")
    few_values = missing / len(df)
    low_density_cols = few_values[few_values > 0.95]
    print(low_density_cols if len(low_density_cols) else "Aucune colonne quasi vide")

    # -------------------------------------------------------------------------
    # 5) COLONNES TRÈS DÉSÉQUILIBRÉES
    # -------------------------------------------------------------------------
    print("\n## 5. Colonnes déséquilibrées")
    imbalance = {}
    for col in df.select_dtypes(include=["object", "category", "bool"]).columns:
        top_freq = df[col].value_counts(normalize=True, dropna=False).values[0]
        if top_freq > 0.80:  # plus de 80% même valeur
            imbalance[col] = round(top_freq*100, 2)

    print(imbalance if imbalance else "Aucune colonne déséquilibrée")

    # -------------------------------------------------------------------------
    # 6) OUTLIERS (z-score > 3)
    # -------------------------------------------------------------------------
    print("\n## 6. Outliers potentiels (z-score > 3)")
    numeric = df.select_dtypes(include=[np.number])
    outliers = {}

    for col in numeric.columns:
        mean = numeric[col].mean()
        std = numeric[col].std()
        if std == 0 or np.isnan(std):
            continue
        z = np.abs((numeric[col] - mean) / std)
        outliers[col] = int((z > 3).sum())

    print(outliers)

    # -------------------------------------------------------------------------
    # 7) DUPLICATION (ligne et colonnes)
    # -------------------------------------------------------------------------
    print("\n## 7. Doublons")
    print("Lignes dupliquées :", df.duplicated().sum())

    column_dups = {}
    for col in df.columns:
        uniques = df[col].nunique(dropna=False)
        if uniques < len(df) * 0.1:  # très peu de valeurs uniques
            column_dups[col] = uniques
    print("Colonnes avec peu de diversité :", column_dups)

    # -------------------------------------------------------------------------
    # 8) COLONNES NON HASHABLES
    # -------------------------------------------------------------------------
    print("\n## 8. Colonnes non-hashables (list, dict, set, ndarray)")
    non_hashable = []

    for col in df.columns:
        if df[col].apply(lambda v: isinstance(v, (list, dict, set, np.ndarray))).any():
            non_hashable.append(col)

    print(non_hashable if non_hashable else "Aucune colonne non hashable")

    # -------------------------------------------------------------------------
    # 9) TOP valeurs textuelles
    # -------------------------------------------------------------------------
    print("\n## 9. Top valeurs des colonnes textuelles (top 5)")
    for col in df.select_dtypes(include=["object"]).columns:
        print(f"\n--- {col} ---")
        print(df[col].value_counts().head(5))

    print("\n" + "="*80 + "\n")
# Appliquer la fonction avancée à beauty_data
advanced_describe(appliances_data, "Appliances")
advanced_describe(music_data, "Music")
advanced_describe(software_data, "Software")
advanced_describe(health_data, "Health")