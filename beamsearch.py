"""
============================================================
  BÚSQUEDA POR HAZ LOCAL — Local Beam Search
  Problema: Maximización de f(x) en dominio continuo
  Equipo G — Inteligencia Artificial 2025
============================================================

Función objetivo (multimodal con varios máximos locales):
    f(x) = sin(x) + sin(2.5x) + 0.5·sin(5x)    x ∈ [0, 10]

Esta función fue elegida porque tiene múltiples picos locales,
lo que obliga al algoritmo a necesitar k>1 para no quedar
atrapado. Permite demostrar visualmente la ventaja del haz.
"""

import random
import time
import math
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ============================================================
# 1. FUNCIÓN OBJETIVO
# ============================================================

def f(x: float) -> float:
    """
    Función objetivo multimodal a MAXIMIZAR.
    Tiene varios máximos locales en [0, 10].

    Args:
        x: punto en el dominio [0, 10]
    Returns:
        valor de la función en x
    """
    return math.sin(x) + math.sin(2.5 * x) + 0.5 * math.sin(5 * x)


# ============================================================
# 2. GENERACIÓN DE VECINOS
# ============================================================

def generar_vecinos(x: float, paso: float, n_vecinos: int,
                    dominio: tuple) -> list:
    """
    Genera n_vecinos perturbaciones aleatorias alrededor de x.
    Cada vecino se obtiene sumando un delta ~ Uniforme(-paso, +paso).
    El resultado se recorta al dominio para no salirse.

    Args:
        x         : estado actual
        paso      : amplitud máxima del desplazamiento
        n_vecinos : cuántos vecinos generar por estado
        dominio   : tupla (min, max) del espacio de búsqueda
    Returns:
        lista de estados vecinos válidos
    """
    vecinos = []
    for _ in range(n_vecinos):
        delta = random.uniform(-paso, paso)
        vecino = x + delta
        # Mantener dentro del dominio [min, max]
        vecino = max(dominio[0], min(dominio[1], vecino))
        vecinos.append(vecino)
    return vecinos


# ============================================================
# 3. ALGORITMO PRINCIPAL — BÚSQUEDA POR HAZ LOCAL
# ============================================================

def busqueda_por_haz_local(
    k: int          = 3,
    max_iter: int   = 100,
    paso: float     = 0.3,
    n_vecinos: int  = 8,
    dominio: tuple  = (0.0, 10.0),
    semilla: int    = None,
    verbose: bool   = True,
    convergencia: float = 1e-9
) -> dict:
    """
    Búsqueda por Haz Local para MAXIMIZAR f(x).

    Descripción del algoritmo:
    --------------------------
    1. Se generan k estados iniciales aleatorios en el dominio.
    2. En cada iteración:
       a) Cada estado del haz genera n_vecinos vecinos.
       b) Todos los vecinos forman un pool global.
       c) Se evalúa f(x) para cada vecino del pool.
       d) Se seleccionan los k mejores (mayor f) como nuevo haz.
    3. Se repite hasta convergencia o max_iter iteraciones.

    La clave es que el filtro es GLOBAL: un vecino de cualquier
    estado compite contra vecinos de todos los demás estados.

    Args:
        k          : ancho del haz (número de estados activos)
        max_iter   : límite de iteraciones
        paso       : tamaño máximo del desplazamiento al generar vecinos
        n_vecinos  : vecinos generados por cada estado del haz
        dominio    : (min, max) del espacio de búsqueda
        semilla    : semilla para reproducibilidad (None = aleatorio)
        verbose    : imprimir log de cada iteración

    Returns:
        dict con: mejor_x, mejor_y, historial_mejor, historial_haz,
                  estados_evaluados, tiempo_ms, iteraciones
    """
    if semilla is not None:
        random.seed(semilla)

    # ----------------------------------------------------------
    # INICIALIZACIÓN: k estados aleatorios en el dominio
    # ----------------------------------------------------------
    haz = [random.uniform(dominio[0], dominio[1]) for _ in range(k)]

    if verbose:
        print("=" * 60)
        print(f"  BÚSQUEDA POR HAZ LOCAL")
        print(f"  k={k}  |  max_iter={max_iter}  |  paso={paso}")
        print(f"  vecinos por estado={n_vecinos}  |  dominio={dominio}")
        print("=" * 60)
        print(f"  Haz inicial : {[round(x, 4) for x in haz]}")
        print(f"  f(x) inicial: {[round(f(x), 4) for x in haz]}")
        print("-" * 60)

    # Registro para graficas
    historial_mejor = []   # mejor f(x) de cada iteración
    historial_haz   = [list(haz)]  # posición del haz en cada iter

    estados_evaluados = 0
    iteracion_final   = 0

    # Medición de tiempo (solo el algoritmo, sin I/O)
    inicio = time.perf_counter()

    # ----------------------------------------------------------
    # BUCLE PRINCIPAL
    # ----------------------------------------------------------
    for iteracion in range(1, max_iter + 1):
        iteracion_final = iteracion

        # PASO A: Expansión — generar vecinos de todos los estados del haz
        pool = []
        for estado in haz:
            vecinos = generar_vecinos(estado, paso, n_vecinos, dominio)
            pool.extend(vecinos)
        estados_evaluados += len(pool)

        # PASO B: Evaluación y ordenamiento — de MAYOR a menor (maximizar)
        pool.sort(key=lambda x: f(x), reverse=True)

        # PASO C: Selección — conservar los k mejores del pool global
        nuevo_haz = pool[:k]

        # Registro del mejor de esta iteración
        mejor_actual = nuevo_haz[0]  # ya está ordenado, [0] es el mejor
        historial_mejor.append(f(mejor_actual))
        historial_haz.append(list(nuevo_haz))

        if verbose:
            print(f"  Iter {iteracion:3d} | "
                  f"haz={[round(x,3) for x in nuevo_haz]} | "
                  f"mejor f={round(f(mejor_actual), 5)}")

        # PASO D: Criterio de parada — convergencia del haz
        mejora = abs(historial_mejor[-1] - historial_mejor[-2]) if len(historial_mejor) >= 2 else 1.0

        if mejora < convergencia:
            if True:
                print(f"\n  *** Convergencia de {convergencia} alcanzada en iteración {iteracion} ***")
            break

        haz = nuevo_haz

    # ----------------------------------------------------------
    # FIN — calcular tiempo y resultado
    # ----------------------------------------------------------
    fin = time.perf_counter()
    tiempo_ms = (fin - inicio) * 1000

    mejor_x = haz[0]
    mejor_y = f(mejor_x)

    if verbose:
        print("-" * 60)
        print(f"  RESULTADO FINAL")
        print(f"  Mejor x encontrado : {round(mejor_x, 6)}")
        print(f"  f(x) máximo        : {round(mejor_y, 6)}")
        print(f"  Iteraciones        : {iteracion_final}")
        print(f"  Estados evaluados  : {estados_evaluados}")
        print(f"  Tiempo de búsqueda : {round(tiempo_ms, 4)} ms")
        print("=" * 60)

    return {
        "mejor_x"           : mejor_x,
        "mejor_y"           : mejor_y,
        "historial_mejor"   : historial_mejor,
        "historial_haz"     : historial_haz,
        "estados_evaluados" : estados_evaluados,
        "tiempo_ms"         : round(tiempo_ms, 4),
        "iteraciones"       : iteracion_final
    }


# ============================================================
# 4. VISUALIZACIÓN
# ============================================================

def graficar_resultados(resultados_por_k: dict, dominio=(0, 10)):
    """
    Genera 3 gráficas para la exposición:
      1. La función con la posición final del haz para cada k
      2. Convergencia: evolución del mejor f(x) por iteración
      3. Tabla comparativa de métricas por k

    Args:
        resultados_por_k : dict { k: resultado } con resultados
                           de ejecutar el algoritmo para distintos k
        dominio          : (min, max) del espacio de búsqueda
    """
    x_vals = np.linspace(dominio[0], dominio[1], 1000)
    y_vals = [f(x) for x in x_vals]

    colores = {1: "#534AB7", 3: "#0F6E56", 5: "#993C1D", 7: "#854F0B"}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Búsqueda por Haz Local — f(x) = sin(x) + sin(2.5x) + 0.5·sin(5x)",
                 fontsize=13, fontweight="bold", y=1.02)

    # ----------------------------------------------------------
    # Gráfica 1: Función + posición final del haz
    # ----------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(x_vals, y_vals, color="#333", linewidth=1.5,
             label="f(x)", zorder=1)
    ax1.axhline(0, color="#aaa", linewidth=0.5, linestyle="--")

    for k, res in resultados_por_k.items():
        color = colores.get(k, "#888")
        haz_final = res["historial_haz"][-1]
        for x in haz_final:
            ax1.scatter(x, f(x), color=color, s=80, zorder=5,
                        edgecolors="white", linewidths=0.8)
        # Marcar el mejor
        ax1.scatter(res["mejor_x"], res["mejor_y"],
                    color=color, s=180, marker="*", zorder=6,
                    edgecolors="white", linewidths=0.8,
                    label=f"k={k}  →  f={round(res['mejor_y'],3)}")

    ax1.set_title("Función objetivo y mejor solución por k", fontsize=11)
    ax1.set_xlabel("x")
    ax1.set_ylabel("f(x)")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.set_xlim(dominio)
    ax1.grid(True, alpha=0.2)

    # ----------------------------------------------------------
    # Gráfica 2: Convergencia del mejor f(x) por iteración
    # ----------------------------------------------------------
    ax2 = axes[1]
    for k, res in resultados_por_k.items():
        color = colores.get(k, "#888")
        iters = list(range(1, len(res["historial_mejor"]) + 1))
        ax2.plot(iters, res["historial_mejor"],
                 color=color, linewidth=1.8, marker="o",
                 markersize=3, label=f"k={k}")

    ax2.set_title("Convergencia: mejor f(x) por iteración", fontsize=11)
    ax2.set_xlabel("Iteración")
    ax2.set_ylabel("Mejor f(x) encontrado")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.2)

    # ----------------------------------------------------------
    # Gráfica 3: Tabla comparativa de métricas
    # ----------------------------------------------------------
    ax3 = axes[2]
    ax3.axis("off")

    columnas = ["k", "Mejor f(x)", "Mejor x", "Iteraciones",
                "Estados eval.", "Tiempo (ms)"]
    filas = []
    for k, res in resultados_por_k.items():
        filas.append([
            str(k),
            str(round(res["mejor_y"], 5)),
            str(round(res["mejor_x"], 4)),
            str(res["iteraciones"]),
            str(res["estados_evaluados"]),
            str(res["tiempo_ms"])
        ])

    tabla = ax3.table(
        cellText=filas,
        colLabels=columnas,
        cellLoc="center",
        loc="center"
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1.1, 2.0)

    # Color de encabezados
    for j in range(len(columnas)):
        tabla[0, j].set_facecolor("#3C3489")
        tabla[0, j].set_text_props(color="white", fontweight="bold")

    # Color de filas por k
    k_list = list(resultados_por_k.keys())
    colores_tabla = ["#EEEDFE", "#E1F5EE", "#FAECE7", "#FAEEDA"]
    for i, k in enumerate(k_list):
        for j in range(len(columnas)):
            tabla[i + 1, j].set_facecolor(colores_tabla[i % len(colores_tabla)])

    ax3.set_title("Comparativa de métricas por k", fontsize=11, pad=20)

    plt.tight_layout()
    plt.savefig("grafica/beam_search_resultados.png",
                dpi=150, bbox_inches="tight")
    plt.show()
    print("\n  Gráfica guardada en: beam_search_resultados.png")


# ============================================================
# 5. EJECUCIÓN PRINCIPAL — comparar distintos valores de k
# ============================================================

if __name__ == "__main__":

    DOMINIO    = (0.0, 10.0)
    MAX_ITER   = 150
    PASO       = 0.3
    N_VECINOS  = 8
    SEMILLA    = 48
    CONVERGENCIA = 1e-9       

    valores_k = [1, 3, 5, 7]  # comparamos 4 anchos de haz

    resultados = {}

    for k in valores_k:
        print(f"\n{'#'*60}")
        print(f"  Ejecutando con k = {k}")
        print(f"{'#'*60}")
        res = busqueda_por_haz_local(
            k          = k,
            max_iter   = MAX_ITER,
            paso       = PASO,
            n_vecinos  = N_VECINOS,
            dominio    = DOMINIO,
            semilla    = SEMILLA,
            verbose    = True,
            convergencia = CONVERGENCIA
        )
        resultados[k] = res

    # Mostrar gráficas comparativas
    graficar_resultados(resultados, dominio=DOMINIO)