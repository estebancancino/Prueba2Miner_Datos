"""
Árbol de decisión implementado desde cero (sin scikit-learn).

Sigue el algoritmo de Hunt descrito en Tan, Steinbach, Karpatne y Kumar,
"Introduction to Data Mining" (2.a ed.), cap. 3:
  - Crecimiento recursivo del árbol, de arriba hacia abajo (top-down), con
    estrategia voraz (greedy): en cada nodo se elige la condición de prueba
    que maximiza la ganancia (disminución de impureza).
  - Medidas de impureza: índice de Gini, entropía y error de clasificación.
  - Atributos continuos: división binaria  A <= v  /  A > v, evaluando como
    candidatos los puntos medios entre valores consecutivos ordenados.
  - Atributos nominales: división binaria  A == v  /  A != v.
  - Pre-poda (early stopping): profundidad máxima, mínimo de registros para
    dividir y mínima disminución de impureza.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Medidas de impureza. Reciben una matriz de conteos (una fila por nodo,
# una columna por clase) y devuelven la impureza de cada fila.
# --------------------------------------------------------------------------

def _proporciones(conteos: np.ndarray) -> np.ndarray:
    conteos = np.atleast_2d(conteos).astype(float)
    n = conteos.sum(axis=1, keepdims=True)
    n[n == 0] = 1.0
    return conteos / n


def gini(conteos: np.ndarray) -> np.ndarray:
    """Gini(t) = 1 - sum_i p_i(t)^2"""
    p = _proporciones(conteos)
    return 1.0 - np.sum(p ** 2, axis=1)


def entropia(conteos: np.ndarray) -> np.ndarray:
    """Entropía(t) = - sum_i p_i(t) log2 p_i(t)   (con 0 log2 0 = 0)"""
    p = _proporciones(conteos)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -np.sum(p * logp, axis=1)


def error_clasificacion(conteos: np.ndarray) -> np.ndarray:
    """Error(t) = 1 - max_i p_i(t)"""
    p = _proporciones(conteos)
    return 1.0 - p.max(axis=1)


CRITERIOS = {"gini": gini, "entropia": entropia, "error": error_clasificacion}


# --------------------------------------------------------------------------
# Estructura del árbol
# --------------------------------------------------------------------------

class Nodo:
    """Nodo del árbol. Si es hoja, `atributo` es None."""

    def __init__(self, conteos, impureza, profundidad):
        self.conteos = conteos              # registros por clase en el nodo
        self.n = int(conteos.sum())         # número de registros
        self.impureza = max(0.0, float(impureza))
        self.profundidad = profundidad
        self.clase = None                   # clase mayoritaria (etiqueta)
        # condición de prueba (solo en nodos internos)
        self.atributo = None                # índice de la columna
        self.umbral = None                  # continuo:  x <= umbral
        self.valor = None                   # nominal:   x == valor
        self.ganancia = 0.0
        self.izq = None                     # rama que cumple la condición
        self.der = None                     # rama que no la cumple

    @property
    def es_hoja(self) -> bool:
        return self.atributo is None


class ArbolDecision:
    """
    Clasificador por árbol de decisión.

    Parámetros
    ----------
    criterio : {"gini", "entropia", "error"}
        Medida de impureza usada para elegir la condición de prueba.
    profundidad_max : int o None
        Profundidad máxima del árbol (None = sin límite).
    min_muestras_division : int
        Número mínimo de registros que debe tener un nodo para dividirse.
    min_disminucion_impureza : float
        Ganancia mínima (Delta) exigida para aceptar una división.
    """

    def __init__(self, criterio="gini", profundidad_max=None,
                 min_muestras_division=2, min_disminucion_impureza=0.0):
        if criterio not in CRITERIOS:
            raise ValueError(f"criterio debe ser uno de {list(CRITERIOS)}")
        self.criterio = criterio
        self.profundidad_max = profundidad_max
        self.min_muestras_division = min_muestras_division
        self.min_disminucion_impureza = min_disminucion_impureza
        self._impureza = CRITERIOS[criterio]

    # ------------------------------------------------------------------
    # Entrenamiento
    # ------------------------------------------------------------------
    def entrenar(self, X, y, nombres_atributos=None, atributos_nominales=()):
        """
        X : array (n_registros, n_atributos). Puede mezclar números y texto.
        y : array (n_registros,) con las etiquetas de clase.
        atributos_nominales : índices o nombres de columnas nominales.
        """
        X = np.asarray(X, dtype=object)
        y = np.asarray(y)
        n, d = X.shape
        self.nombres_atributos = (list(nombres_atributos)
                                  if nombres_atributos is not None
                                  else [f"x{j}" for j in range(d)])
        nominales = {self.nombres_atributos.index(a) if isinstance(a, str) else a
                     for a in atributos_nominales}
        self.es_nominal = [j in nominales for j in range(d)]

        # columnas continuas como float para ordenar rápido
        self._X_num = {j: X[:, j].astype(float)
                       for j in range(d) if not self.es_nominal[j]}
        self._X_nom = {j: X[:, j].astype(str)
                       for j in range(d) if self.es_nominal[j]}

        self.clases_, y_idx = np.unique(y, return_inverse=True)
        self._y = y_idx
        self._k = len(self.clases_)
        self.importancia_ = np.zeros(d)
        self._n_total = n

        self.raiz = self._crecer(np.arange(n), profundidad=0)

        total = self.importancia_.sum()
        if total > 0:
            self.importancia_ = self.importancia_ / total
        del self._X_num, self._X_nom, self._y
        return self

    def _conteos(self, idx):
        return np.bincount(self._y[idx], minlength=self._k)

    def _crecer(self, idx, profundidad):
        """Algoritmo de Hunt (recursivo)."""
        conteos = self._conteos(idx)
        nodo = Nodo(conteos, self._impureza(conteos)[0], profundidad)
        nodo.clase = self.clases_[int(np.argmax(conteos))]

        # Condiciones de parada (el nodo queda como hoja)
        if (nodo.impureza == 0.0                                   # nodo puro
                or len(idx) < self.min_muestras_division
                or (self.profundidad_max is not None
                    and profundidad >= self.profundidad_max)):
            return nodo

        mejor = self._mejor_division(idx, nodo.impureza)
        if mejor is None or mejor["ganancia"] <= self.min_disminucion_impureza:
            return nodo                                            # sin ganancia útil

        nodo.atributo = mejor["atributo"]
        nodo.umbral = mejor.get("umbral")
        nodo.valor = mejor.get("valor")
        nodo.ganancia = mejor["ganancia"]
        # importancia: disminución de impureza ponderada por fracción de registros
        self.importancia_[nodo.atributo] += (len(idx) / self._n_total) * nodo.ganancia

        mascara = mejor["mascara"]
        nodo.izq = self._crecer(idx[mascara], profundidad + 1)
        nodo.der = self._crecer(idx[~mascara], profundidad + 1)
        return nodo

    def _mejor_division(self, idx, impureza_padre):
        """Evalúa todas las condiciones de prueba y retorna la de mayor ganancia."""
        mejor = None
        n = len(idx)
        y = self._y[idx]
        total = np.bincount(y, minlength=self._k)

        for j in range(len(self.nombres_atributos)):
            if self.es_nominal[j]:
                x = self._X_nom[j][idx]
                for v in np.unique(x):
                    m = x == v
                    nl = m.sum()
                    if nl == 0 or nl == n:
                        continue
                    izq = np.bincount(y[m], minlength=self._k)
                    der = total - izq
                    imp = (nl / n) * self._impureza(izq)[0] + \
                          ((n - nl) / n) * self._impureza(der)[0]
                    ganancia = impureza_padre - imp
                    if mejor is None or ganancia > mejor["ganancia"] + 1e-12:
                        mejor = {"atributo": j, "valor": v,
                                 "ganancia": ganancia, "mascara": m}
            else:
                x = self._X_num[j][idx]
                orden = np.argsort(x, kind="mergesort")
                xs, ys = x[orden], y[orden]
                # conteos acumulados por clase: izquierda = primeros i+1 registros
                acum = np.cumsum(np.eye(self._k, dtype=int)[ys], axis=0)[:-1]
                validos = xs[:-1] < xs[1:]          # solo entre valores distintos
                if not validos.any():
                    continue
                izq = acum[validos]
                der = total - izq
                nl = izq.sum(axis=1)
                imp = (nl / n) * self._impureza(izq) + \
                      ((n - nl) / n) * self._impureza(der)
                i = int(np.argmin(imp))
                ganancia = impureza_padre - imp[i]
                if mejor is None or ganancia > mejor["ganancia"] + 1e-12:
                    pos = np.flatnonzero(validos)[i]
                    umbral = (xs[pos] + xs[pos + 1]) / 2.0
                    mejor = {"atributo": j, "umbral": umbral,
                             "ganancia": ganancia, "mascara": x <= umbral}
        return mejor

    # ------------------------------------------------------------------
    # Clasificación
    # ------------------------------------------------------------------
    def _cumple(self, nodo, registro):
        v = registro[nodo.atributo]
        if nodo.umbral is not None:
            return float(v) <= nodo.umbral
        return str(v) == nodo.valor

    def predecir_registro(self, registro):
        nodo = self.raiz
        while not nodo.es_hoja:
            nodo = nodo.izq if self._cumple(nodo, registro) else nodo.der
        return nodo.clase

    def predecir(self, X):
        X = np.asarray(X, dtype=object)
        return np.array([self.predecir_registro(r) for r in X])

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------
    def condicion(self, nodo):
        a = self.nombres_atributos[nodo.atributo]
        if nodo.umbral is not None:
            return f"{a} <= {nodo.umbral:.4g}"
        return f"{a} == {nodo.valor}"

    def profundidad(self, nodo=None):
        nodo = nodo or self.raiz
        if nodo.es_hoja:
            return 0
        return 1 + max(self.profundidad(nodo.izq), self.profundidad(nodo.der))

    def n_hojas(self, nodo=None):
        nodo = nodo or self.raiz
        if nodo.es_hoja:
            return 1
        return self.n_hojas(nodo.izq) + self.n_hojas(nodo.der)

    def a_texto(self):
        """Representación del árbol como reglas indentadas."""
        lineas = []

        def rec(nodo, sangria):
            info = f"[n={nodo.n}, {self.criterio}={nodo.impureza:.3f}, " \
                   f"conteos={dict(zip(self.clases_.tolist(), nodo.conteos.tolist()))}]"
            if nodo.es_hoja:
                lineas.append(f"{sangria}-> clase = {nodo.clase}  {info}")
                return
            lineas.append(f"{sangria}si {self.condicion(nodo)}:  {info}")
            rec(nodo.izq, sangria + "    ")
            lineas.append(f"{sangria}si no:")
            rec(nodo.der, sangria + "    ")

        rec(self.raiz, "")
        return "\n".join(lineas)

    def reglas(self):
        """Lista de reglas de clasificación (una por hoja)."""
        out = []

        def rec(nodo, conds):
            if nodo.es_hoja:
                out.append((list(conds), nodo.clase, nodo.n))
                return
            c = self.condicion(nodo)
            neg = c.replace("<=", ">") if nodo.umbral is not None else c.replace("==", "!=")
            rec(nodo.izq, conds + [c])
            rec(nodo.der, conds + [neg])

        rec(self.raiz, [])
        return out
