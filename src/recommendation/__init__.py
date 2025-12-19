"""
Module de recommandation
========================
Contient les modèles de recommandation:
- Baseline (Popularité)
- LSA (Content-Based)
- k-NN (Collaborative Filtering)
"""

from .baseline import BaselineRecommender
from .lsa import LSARecommender
from .knn import KNNRecommender
