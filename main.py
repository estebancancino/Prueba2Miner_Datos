"""
Experimento principal: árbol de decisión sobre Breast Cancer Wisconsin
(Diagnostic). Clasifica tumores en M (maligno) o B (benigno) a partir de 30
atributos continuos extraídos de imágenes de punción (FNA).

Protocolo (Tan et al., cap. 3, selección y evaluación de modelos):
  1. Partición estratificada 60 % entrenamiento / 20 % validación / 20 % prueba.
  2. Selección de modelo: para cada criterio de impureza y cada profundidad
     máxima 1..10 se entrena con el conjunto de entrenamiento y se mide el
     error en validación. Se elige el menor error de validación; en caso de
     empate, el árbol más simple (menor profundidad).
  3. Modelo final: se reentrena con entrenamiento + validación usando los
     hiperparámetros elegidos y se evalúa una sola vez en prueba.

Uso:  python main.py          (resultados en la carpeta resultados/)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))
from arbol_decision import ArbolDecision          # noqa: E402
from evaluacion import (particion_estratificada,  # noqa: E402
                        matriz_confusion, metricas)
from graficos import dibujar_arbol, curva_profundidad  # noqa: E402

SEMILLA = 42
PROFUNDIDADES = list(range(1, 11))
CRITERIOS = ["gini", "entropia", "error"]
CLASE_POSITIVA = "M"
SALIDA = RAIZ / "resultados"
SALIDA.mkdir(exist_ok=True)

# ---------------------------------------------------------------- datos
datos = pd.read_csv(RAIZ / "data" / "breast_cancer_wisconsin.csv")
atributos = [c for c in datos.columns if c != "diagnostico"]
X = datos[atributos].to_numpy()
y = datos["diagnostico"].to_numpy()
print(f"Registros: {len(y)}   Atributos: {len(atributos)}   "
      f"Clases: {dict(zip(*np.unique(y, return_counts=True)))}")

i_ent, i_val, i_pru = particion_estratificada(y, (0.6, 0.2, 0.2), SEMILLA)
print(f"Entrenamiento: {len(i_ent)}   Validación: {len(i_val)}   Prueba: {len(i_pru)}")

# ---------------------------------------------------- selección de modelo
filas = []
for criterio in CRITERIOS:
    for p in PROFUNDIDADES:
        arbol = ArbolDecision(criterio=criterio, profundidad_max=p)
        arbol.entrenar(X[i_ent], y[i_ent], nombres_atributos=atributos)
        filas.append({
            "criterio": criterio, "profundidad_max": p,
            "hojas": arbol.n_hojas(),
            "error_entrenamiento": 1 - np.mean(arbol.predecir(X[i_ent]) == y[i_ent]),
            "error_validacion": 1 - np.mean(arbol.predecir(X[i_val]) == y[i_val]),
        })
seleccion = pd.DataFrame(filas)
seleccion.to_csv(SALIDA / "seleccion_modelo.csv", index=False, float_format="%.4f")

orden_crit = {c: i for i, c in enumerate(CRITERIOS)}
mejor = (seleccion.assign(_c=seleccion["criterio"].map(orden_crit))
         .sort_values(["error_validacion", "profundidad_max", "_c"]).iloc[0])
criterio_final, prof_final = mejor["criterio"], int(mejor["profundidad_max"])
print("\nError de validación por profundidad (filas) y criterio (columnas):")
print(seleccion.pivot(index="profundidad_max", columns="criterio",
                      values="error_validacion")[CRITERIOS].round(4).to_string())
print(f"\nHiperparámetros elegidos: criterio={criterio_final}, "
      f"profundidad_max={prof_final}")

g = seleccion[seleccion["criterio"] == criterio_final]
curva_profundidad(PROFUNDIDADES, g["error_entrenamiento"].tolist(),
                  g["error_validacion"].tolist(), prof_final,
                  SALIDA / "curva_profundidad.png")

# ------------------------------------------------------------ modelo final
i_final = np.concatenate([i_ent, i_val])
modelo = ArbolDecision(criterio=criterio_final, profundidad_max=prof_final)
modelo.entrenar(X[i_final], y[i_final], nombres_atributos=atributos)

pred_pru = modelo.predecir(X[i_pru])
m_pru = metricas(y[i_pru], pred_pru, CLASE_POSITIVA)
m_ent = metricas(y[i_final], modelo.predecir(X[i_final]), CLASE_POSITIVA)
cm = matriz_confusion(y[i_pru], pred_pru, ["M", "B"])

importancia = (pd.Series(modelo.importancia_, index=atributos)
               .sort_values(ascending=False))
importancia = importancia[importancia > 0]

print(f"\nÁrbol final: profundidad={modelo.profundidad()}, hojas={modelo.n_hojas()}")
print(modelo.a_texto())
print("\nReglas de clasificación:")
for conds, clase, n in modelo.reglas():
    print(f"  SI {' Y '.join(conds)} ENTONCES {clase}   (n={n})")
print(f"\nError de entrenamiento (ent+val): {m_ent['error']:.4f}")
print("Conjunto de prueba:")
for k in ("exactitud", "precision", "recall", "f1"):
    print(f"  {k:10s} {m_pru[k]:.4f}")
print("Matriz de confusión (filas=real, columnas=predicho, orden M, B):")
print(cm)
print("\nImportancia de atributos (disminución de impureza ponderada):")
print(importancia.round(4).to_string())

# ---------------------------------------------------------------- archivos
(SALIDA / "arbol.txt").write_text(modelo.a_texto() + "\n", encoding="utf-8")
(SALIDA / "reglas.txt").write_text(
    "\n".join(f"SI {' Y '.join(c)} ENTONCES {k}   (n={n})"
              for c, k, n in modelo.reglas()) + "\n", encoding="utf-8")
importancia.to_csv(SALIDA / "importancia_atributos.csv", header=["importancia"])
json.dump({
    "semilla": SEMILLA,
    "tamanos": {"entrenamiento": len(i_ent), "validacion": len(i_val),
                "prueba": len(i_pru)},
    "criterio": criterio_final, "profundidad_max": prof_final,
    "profundidad_real": modelo.profundidad(), "hojas": modelo.n_hojas(),
    "error_entrenamiento": round(float(m_ent["error"]), 4),
    "prueba": {k: round(float(v), 4) for k, v in m_pru.items()},
    "matriz_confusion": {"orden": ["M", "B"], "valores": cm.tolist()},
}, open(SALIDA / "metricas.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
dibujar_arbol(modelo, SALIDA / "arbol.png")
print(f"\nResultados guardados en {SALIDA}/")
