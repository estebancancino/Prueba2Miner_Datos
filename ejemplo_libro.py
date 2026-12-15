"""
Verificación con el ejemplo de préstamos del libro (Tan et al., cap. 3):
10 registros con atributos binario (propietario), nominal (estado_civil) y
continuo (ingreso_anual, en miles), y clase 'moroso'.

Muestra el cálculo del índice de Gini para cada umbral candidato de
ingreso_anual (el libro obtiene el mínimo Gini = 0,300 en v ≈ 97) y el
árbol completo que construye la implementación.

Uso:  python ejemplo_libro.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from arbol_decision import ArbolDecision, gini  # noqa: E402

datos = pd.read_csv(Path(__file__).parent / "data" / "ejemplo_libro_prestamos.csv")
atributos = ["propietario", "estado_civil", "ingreso_anual"]
X, y = datos[atributos].to_numpy(dtype=object), datos["moroso"].to_numpy()

print("Gini del nodo raíz:", round(gini(np.array([7, 3]))[0], 3))

print("\nUmbrales candidatos para ingreso_anual (Gini ponderado de la división):")
ingreso = datos["ingreso_anual"].to_numpy(float)
valores = np.sort(np.unique(ingreso))
for v in (valores[:-1] + valores[1:]) / 2:
    izq = np.array([np.sum((ingreso <= v) & (y == c)) for c in ("No", "Si")])
    der = np.array([np.sum((ingreso > v) & (y == c)) for c in ("No", "Si")])
    g = (izq.sum() * gini(izq)[0] + der.sum() * gini(der)[0]) / len(y)
    print(f"  ingreso_anual <= {v:6.1f}   Gini = {g:.3f}")

arbol = ArbolDecision(criterio="gini").entrenar(
    X, y, nombres_atributos=atributos,
    atributos_nominales=["propietario", "estado_civil"])

print("\nÁrbol construido:\n")
print(arbol.a_texto())
print("\nExactitud en entrenamiento:", np.mean(arbol.predecir(X) == y))
