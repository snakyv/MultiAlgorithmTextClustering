from typing import Dict, Any
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

def run_kmeans(X, k: int, random_state: int = 42) -> np.ndarray:
    model = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
    return model.fit_predict(X)

def run_dbscan(X, eps: float = 0.9, min_samples: int = 2, metric: str = "cosine") -> np.ndarray:
    # Для TF-IDF текстів краще працює косинусна відстань
    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    # DBSCAN потребує щільну матрицю, якщо metric="euclidean".
    # Для "cosine" можна подавати розріджену.
    return model.fit_predict(X)

def run_agglomerative(X, k: int, linkage: str = "ward") -> np.ndarray:
    # 'ward' працює лише з евклідовою відстанню та щільними даними
    dense = X.toarray() if hasattr(X, "toarray") else X
    model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
    return model.fit_predict(dense)

def get_algorithms(k: int) -> Dict[str, Any]:
    """
    Повертає набір лямбда-функцій для запуску кожного алгоритму.
    """
    return {
        "kmeans": lambda X: run_kmeans(X, k),
        "dbscan": lambda X: run_dbscan(X, eps=0.8, min_samples=2, metric="cosine"),
        "agglomerative": lambda X: run_agglomerative(X, k, linkage="ward"),
    }
