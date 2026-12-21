# Árboles de decisión para clasificación (implementación desde cero)

**Curso:** Minería de Datos · **Prueba 2**: Estudio e implementación de algoritmos de minería de datos
**Técnica:** Clasificación · **Algoritmo:** Árboles de decisión (Decision Trees)
**Integrantes:** Rayen Ancamilla y Esteban Cancino

**Video demostrativo (≤ 3 min):** _https://youtu.be/se052bw40F8_
**Reporte:** [`reporte/reporte.pdf`](reporte/reporte.pdf)

---

## Descripción

El repositorio contiene una implementación completa de un **árbol de decisión**, escrita solo con `numpy`. No usa scikit-learn ni otra biblioteca de aprendizaje automático. Sigue el **algoritmo de Hunt** descrito en Tan, Steinbach, Karpatne y Kumar, *Introduction to Data Mining* (2.ª ed.), capítulo 3.

| Componente | Detalle |
|---|---|
| Construcción | Recursiva, de arriba hacia abajo, voraz (`ArbolDecision._crecer`) |
| Medidas de impureza | Índice de Gini, entropía y error de clasificación (`criterio`) |
| Selección de la condición | Máxima ganancia Δ = I(padre) − Σ (Nⱼ/N)·I(hijoⱼ) |
| Atributos continuos | División binaria `A <= v`, con `v` igual al punto medio entre valores ordenados consecutivos (sumas acumuladas, O(n log n)) |
| Atributos nominales | División binaria `A == v` / `A != v` |
| Pre-poda | `profundidad_max`, `min_muestras_division`, `min_disminucion_impureza` |
| Salidas | Predicción, árbol en texto, reglas SI–ENTONCES, importancia de atributos y figura del árbol |

La partición estratificada y las métricas (exactitud, precisión, recall, F1 y matriz de confusión) también se implementaron a mano, en `src/evaluacion.py`.

## Estructura

```
arbol-decision/
├── main.py                     # experimento principal (Breast Cancer Wisconsin)
├── ejemplo_libro.py            # verificación con el ejemplo de préstamos de Tan et al.
├── src/
│   ├── arbol_decision.py       # clase ArbolDecision + medidas de impureza
│   ├── evaluacion.py           # partición estratificada y métricas
│   └── graficos.py             # dibujo del árbol y curva de error
├── data/
│   ├── breast_cancer_wisconsin.csv    # 569 registros, 30 atributos, clase M/B
│   └── ejemplo_libro_prestamos.csv    # 10 registros del ejemplo del libro
├── resultados/                 # generado por main.py
├── reporte/                    # reporte.tex y reporte.pdf
└── requirements.txt
```

## Conjunto de datos

**Breast Cancer Wisconsin (Diagnostic)**, de Wolberg et al. (UCI Machine Learning Repository, doi:10.24432/C5DW2B). Contiene 569 tumores: 357 benignos (`B`) y 212 malignos (`M`). Sus 30 atributos continuos describen los núcleos celulares en imágenes de punción aspirativa. Para cada una de 10 características se registran la media (`mean_*`), el error estándar (`*_error`) y el peor valor (`worst_*`). El conjunto no tiene valores faltantes. La columna de clase es `diagnostico`.

## Dependencias

- Python ≥ 3.9
- `numpy`, `pandas` (lectura del CSV), `matplotlib` (figuras)

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
# 1) Verificación con el ejemplo del libro (cálculo de Gini paso a paso)
python ejemplo_libro.py

# 2) Experimento completo
python main.py
```

`main.py` sigue estos pasos con la semilla fija `42`:

1. Divide los datos en forma estratificada: 60 % entrenamiento (341), 20 % validación (113) y 20 % prueba (115).
2. Entrena un árbol para cada criterio (`gini`, `entropia`, `error`) y cada `profundidad_max` de 1 a 10, y mide el error de validación. Elige el menor error y, en caso de empate, el árbol más simple.
3. Reentrena con entrenamiento + validación usando los hiperparámetros elegidos y evalúa una sola vez en prueba.

Archivos generados en `resultados/`:

| Archivo | Contenido |
|---|---|
| `seleccion_modelo.csv` | error de entrenamiento y validación por criterio y profundidad |
| `curva_profundidad.png` | curva de error vs. profundidad (sobreajuste) |
| `arbol.png`, `arbol.txt` | árbol final, como figura y como texto |
| `reglas.txt` | reglas SI–ENTONCES (una por hoja) |
| `importancia_atributos.csv` | importancia de cada atributo |
| `metricas.json` | hiperparámetros, métricas y matriz de confusión |

## Resultados (reproducibles con `python main.py`)

- Hiperparámetros elegidos: **entropía, profundidad máxima 4**. El árbol final tiene 12 hojas.
- Conjunto de prueba (115 registros, clase positiva M):

| Exactitud | Precisión | Recall | F1 |
|---|---|---|---|
| 0,922 | 0,947 | 0,837 | 0,889 |

- Matriz de confusión (filas = real, columnas = predicho): M → [36, 7], B → [2, 70].
- Atributo más importante: `worst_concave_points` (62,6 % de la disminución de impureza), que además es la condición de la raíz.

## Uso de la clase en otro código

```python
import sys; sys.path.insert(0, "src")
from arbol_decision import ArbolDecision

arbol = ArbolDecision(criterio="gini", profundidad_max=3)
arbol.entrenar(X, y, nombres_atributos=nombres, atributos_nominales=["color"])
y_pred = arbol.predecir(X_nuevo)
print(arbol.a_texto())
```

## Referencias

- Tan, P.-N., Steinbach, M., Karpatne, A. y Kumar, V. (2019). *Introduction to Data Mining* (2.ª ed.). Pearson.
- Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1), 81–106.
- Breiman, L., Friedman, J., Olshen, R. y Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
- Wolberg, W., Mangasarian, O., Street, N. y Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository.
