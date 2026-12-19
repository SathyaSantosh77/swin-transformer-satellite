"""Confusion matrix and per-class metrics."""
import numpy as np


def confusion_matrix(labels, predictions, num_classes: int) -> np.ndarray:
    """matrix[true][predicted] = number of images."""
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (np.asarray(labels, dtype=int), np.asarray(predictions, dtype=int)), 1)
    return matrix


def per_class_report(matrix: np.ndarray, classes) -> list[dict]:
    """Recall, precision, F1 and image count for each class. A class that is never predicted gets precision 0."""
    rows = []
    for i, name in enumerate(classes):
        correct, actual, predicted = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
        recall = correct / actual if actual else 0.0
        precision = correct / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"class": name, "images": int(actual), "recall": round(float(recall), 4),
                     "precision": round(float(precision), 4), "f1": round(float(f1), 4)})
    return rows


def top_confusions(matrix: np.ndarray, classes, n: int = 10) -> list[tuple[str, str, int]]:
    """The n most frequent mistakes as (true class, predicted class, count), most frequent first."""
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    order = np.argsort(-errors, axis=None, kind="stable")[:n]
    pairs = [np.unravel_index(i, errors.shape) for i in order]
    return [(classes[t], classes[p], int(errors[t, p])) for t, p in pairs if errors[t, p] > 0]
