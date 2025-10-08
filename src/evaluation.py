from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, silhouette_score,
    davies_bouldin_score, calinski_harabasz_score
)
from sklearn.metrics.cluster import contingency_matrix
from scipy.optimize import linear_sum_assignment

def _map_clusters_to_classes(y_true: List[str], y_pred: np.ndarray) -> Tuple[np.ndarray, Dict[int, str]]:
    """
    Вирівнюємо кластери під істинні класи через задачу призначення (Hungarian).
    Повертає: y_pred_mapped (у простір класів) і словник відображення.
    """
    classes = np.array(sorted(list(set(y_true))))
    class_to_index = {c: i for i, c in enumerate(classes)}
    y_true_idx = np.array([class_to_index[c] for c in y_true], dtype=int)

    # Побудова матриці відповідностей (кластер -> клас)
    contingency = contingency_matrix(y_true_idx, y_pred, sparse=False)
    # Максимізація збігів: перетворюємо в вартість для мінімізації
    cost = contingency.max() - contingency
    row_ind, col_ind = linear_sum_assignment(cost)

    # Створюємо мапу: cluster_label -> class_name
    cluster_labels = np.array(sorted(list(set(y_pred))), dtype=int)
    mapping = {}
    for r, c in zip(row_ind, col_ind):
        if r < contingency.shape[0] and c < contingency.shape[1]:
            cluster = cluster_labels[c]
            clazz = classes[r]
            mapping[cluster] = clazz

    # Якщо є кластери без призначення (наприклад, -1 у DBSCAN), мапимо їх у спеціальний клас
    for cluster in cluster_labels:
        if cluster not in mapping:
            mapping[cluster] = "__noise__"

    # Формуємо y_pred у просторі класів
    y_pred_mapped = np.array([mapping[cl] for cl in y_pred])
    return y_pred_mapped, mapping

def external_scores(y_true: List[str], y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Precision/Recall/F1 після найкращого відображення кластерів у класи.
    """
    y_pred_mapped, mapping = _map_clusters_to_classes(y_true, y_pred)

    # Повний звіт у вигляді рядка (macro/micro включно)
    report = classification_report(y_true, y_pred_mapped, digits=3, zero_division=0, output_dict=True)
    conf = confusion_matrix(y_true, y_pred_mapped, labels=sorted(list(set(y_true))))
    return {
        "mapping": mapping,
        "report": report,
        "confusion_matrix": conf,
    }

def internal_scores(X, labels: np.ndarray) -> Dict[str, float]:
    """
    Внутрішні метрики якості кластеризації (не потребують істини).
    Обережно: silhouette_score вимагає >=2 унікальних кластерів, без суцільного -1.
    """
    uniq = set(labels.tolist())
    scores = {}
    try:
        if len(uniq) >= 2 and not (len(uniq) == 1 and (-1 in uniq)):
            scores["silhouette"] = float(silhouette_score(X, labels, metric="cosine"))
    except Exception:
        pass
    try:
        scores["davies_bouldin"] = float(davies_bouldin_score(X.toarray() if hasattr(X, "toarray") else X, labels))
    except Exception:
        pass
    try:
        scores["calinski_harabasz"] = float(calinski_harabasz_score(X.toarray() if hasattr(X, "toarray") else X, labels))
    except Exception:
        pass
    return scores

def dump_report_csv(base_path: str, algo_name: str, filenames: List[str], y_true: List[str], labels: np.ndarray, mapped: Dict[int, str]):
    """
    Зберігає CSV зі співвідношенням: файл – істинний клас – кластер – призначений клас.
    """
    df = pd.DataFrame({
        "filename": filenames,
        "true_class": y_true,
        "cluster": labels,
        "mapped_class": [mapped[cl] for cl in labels]
    })
    out = f"{base_path}/{algo_name}_assignments.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
