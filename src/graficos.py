"""Figuras: dibujo del árbol, curva de error vs. profundidad e importancia."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORES = {"B": "#d8ecd5", "M": "#f6d3cf"}


def dibujar_arbol(arbol, ruta, titulo=None):
    """Dibuja el árbol con matplotlib (sin dependencias externas)."""
    posiciones, aristas = {}, []
    contador = [0]

    def ubicar(nodo, prof):
        if nodo.es_hoja:
            x = contador[0]
            contador[0] += 1
        else:
            xi = ubicar(nodo.izq, prof + 1)
            xd = ubicar(nodo.der, prof + 1)
            x = (xi + xd) / 2
            aristas.append((nodo, nodo.izq, "sí"))
            aristas.append((nodo, nodo.der, "no"))
        posiciones[id(nodo)] = (x, -prof, nodo)
        return x

    ubicar(arbol.raiz, 0)
    hojas = contador[0]
    prof = arbol.profundidad()
    fig, ax = plt.subplots(figsize=(max(6, 0.95 * hojas), 1.05 * (prof + 1) + 0.3))
    ax.axis("off")

    for padre, hijo, etiqueta in aristas:
        x0, y0, _ = posiciones[id(padre)]
        x1, y1, _ = posiciones[id(hijo)]
        ax.plot([x0, x1], [y0 - 0.18, y1 + 0.18], color="#888", lw=0.9, zorder=1)
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, etiqueta, fontsize=7.5,
                color="#555", ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.5))

    for x, y, nodo in posiciones.values():
        cuenta = "/".join(f"{c}:{k}" for c, k in zip(arbol.clases_, nodo.conteos))
        if nodo.es_hoja:
            txt = f"clase {nodo.clase}\n{cuenta}"
            fc = COLORES.get(str(nodo.clase), "#eee")
        else:
            nombre = arbol.nombres_atributos[nodo.atributo].replace("_", "\n", 1).replace("_", " ")
            txt = f"{nombre}\n<= {nodo.umbral:.3g}\n{cuenta}" if nodo.umbral is not None \
                else f"{nombre}\n== {nodo.valor}\n{cuenta}"
            fc = "#e8eef7"
        ax.text(x, y, txt, ha="center", va="center", fontsize=7, zorder=2, linespacing=1.05,
                bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec="#555", lw=0.7))

    ax.set_xlim(-0.6, hojas - 0.4)
    ax.set_ylim(-prof - 0.5, 0.5)
    if titulo:
        ax.set_title(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)


def curva_profundidad(profundidades, err_ent, err_val, elegida, ruta):
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(profundidades, err_ent, "o-", color="#2a6fb0", ms=3.5, lw=1.4,
            label="Entrenamiento")
    ax.plot(profundidades, err_val, "s-", color="#d1495b", ms=3.5, lw=1.4,
            label="Validación")
    ax.axvline(elegida, color="#555", ls=":", lw=1)
    ax.text(elegida + 0.15, max(err_val) * 0.95, f"elegida = {elegida}",
            fontsize=7.5, color="#333")
    ax.set_xlabel("Profundidad máxima del árbol", fontsize=8)
    ax.set_ylabel("Tasa de error", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_xticks(profundidades)
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)
