"""Partición de datos y métricas de evaluación (implementadas con numpy)."""

import numpy as np


def particion_estratificada(y, fracciones=(0.6, 0.2, 0.2), semilla=42):
    """Divide los índices en entrenamiento / validación / prueba manteniendo
    la proporción de cada clase en los tres conjuntos."""
    rng = np.random.default_rng(semilla)
    y = np.asarray(y)
    partes = [[], [], []]
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n = len(idx)
        c1 = int(round(fracciones[0] * n))
        c2 = c1 + int(round(fracciones[1] * n))
        partes[0].extend(idx[:c1])
        partes[1].extend(idx[c1:c2])
        partes[2].extend(idx[c2:])
    return [np.sort(np.array(p)) for p in partes]


def matriz_confusion(y_real, y_pred, clases):
    """Filas = clase real, columnas = clase predicha."""
    pos = {c: i for i, c in enumerate(clases)}
    m = np.zeros((len(clases), len(clases)), dtype=int)
    for r, p in zip(y_real, y_pred):
        m[pos[r], pos[p]] += 1
    return m


def metricas(y_real, y_pred, positiva):
    y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)
    tp = np.sum((y_pred == positiva) & (y_real == positiva))
    fp = np.sum((y_pred == positiva) & (y_real != positiva))
    fn = np.sum((y_pred != positiva) & (y_real == positiva))
    exactitud = np.mean(y_real == y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"exactitud": exactitud, "error": 1 - exactitud,
            "precision": precision, "recall": recall, "f1": f1}
