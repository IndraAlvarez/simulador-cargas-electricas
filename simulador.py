#!/usr/bin/env python3
"""
Simulador de cargas eléctricas puntuales, fuerzas y campo eléctrico.
Mecánica y Electromagnetismo - Proyecto final (tercer parcial)

Modelo físico (SI):
    Ley de Coulomb (vectorial):  F_i = sum_j k q_i q_j (r_i - r_j) / |r_i - r_j|^3
    Campo eléctrico:             E(P) = sum_j k q_j (P - r_j) / |P - r_j|^3
    Relación:                    F = q E

El signo de las cargas queda incluido en la dirección: q_i q_j > 0 repele,
q_i q_j < 0 atrae.

Uso:
    python simulador.py          # modo interactivo
    python simulador.py --demo   # ejecuta los tres casos de prueba y guarda figuras
"""
import argparse
import math
import os
import sys

import numpy as np
import matplotlib

if "--demo" in sys.argv or not os.environ.get("DISPLAY", "x"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = 8.99e9  # N m^2 / C^2
EPS = 1e-12  # tolerancia para posiciones iguales

UNIDADES_CARGA = {"C": 1.0, "mC": 1e-3, "uC": 1e-6, "nC": 1e-9}
UNIDADES_LONG = {"m": 1.0, "cm": 1e-2, "mm": 1e-3}

COLOR_POS = "tab:red"
COLOR_NEG = "tab:blue"


# ----------------------------------------------------------------------------
# Modelo físico
# ----------------------------------------------------------------------------
class Carga:
    def __init__(self, q, pos, nombre):
        self.q = float(q)                      # C
        self.pos = np.array(pos, dtype=float)  # m, siempre vector 2D (y=0 en 1D)
        self.nombre = nombre


def fuerzas_sobre(cargas, idx):
    """Fuerza individual de cada carga j != idx sobre la carga idx.
    Devuelve lista de (nombre_j, distancia, vector_F) y la fuerza neta."""
    ci = cargas[idx]
    detalle = []
    neta = np.zeros(2)
    for j, cj in enumerate(cargas):
        if j == idx:
            continue  # una carga no ejerce fuerza sobre sí misma
        d = ci.pos - cj.pos
        r = np.linalg.norm(d)
        F = K * ci.q * cj.q * d / r**3 + 0.0  # +0.0 evita "-0"
        detalle.append((cj.nombre, r, F))
        neta += F
    return detalle, neta + 0.0


def campo_en(cargas, punto):
    """Campo eléctrico total en 'punto' y contribución de cada carga."""
    total = np.zeros(2)
    partes = []
    for c in cargas:
        d = punto - c.pos
        r = np.linalg.norm(d)
        E = K * c.q * d / r**3
        partes.append((c.nombre, r, E))
        total += E
    return total, partes


def campo_valido(cargas, punto):
    return all(np.linalg.norm(punto - c.pos) > EPS for c in cargas)


def sentido_1d(Fx, tol=1e-15):
    if abs(Fx) < tol:
        return "nulo"
    return "+x (hacia la derecha)" if Fx > 0 else "-x (hacia la izquierda)"


# ----------------------------------------------------------------------------
# Reporte en consola
# ----------------------------------------------------------------------------
def imprimir_resultados(cargas, idx, puntos, modo):
    dim1 = modo == 1
    print("\n" + "=" * 70)
    print(f"FUERZAS SOBRE {cargas[idx].nombre} "
          f"(q = {cargas[idx].q:.4e} C)  [unidades SI]")
    print("=" * 70)
    detalle, neta = fuerzas_sobre(cargas, idx)
    for nombre, r, F in detalle:
        tipo = "repulsiva" if cargas[idx].q * next(
            c.q for c in cargas if c.nombre == nombre) > 0 else "atractiva"
        if dim1:
            print(f"  desde {nombre}: r = {r:.4f} m | Fx = {F[0]:+.4e} N | "
                  f"{tipo} | sentido {sentido_1d(F[0])}")
        else:
            print(f"  desde {nombre}: r = {r:.4f} m | Fx = {F[0]:+.4e} N, "
                  f"Fy = {F[1]:+.4e} N | |F| = {np.linalg.norm(F):.4e} N | {tipo}")
    mag = np.linalg.norm(neta)
    if dim1:
        print(f"  FUERZA NETA: Fx = {neta[0]:+.4e} N | |F| = {mag:.4e} N | "
              f"sentido {sentido_1d(neta[0])}")
    else:
        ang = math.degrees(math.atan2(neta[1], neta[0])) if mag > 0 else float("nan")
        print(f"  FUERZA NETA: Fx = {neta[0]:+.4e} N, Fy = {neta[1]:+.4e} N")
        print(f"               |F| = {mag:.4e} N | dirección = {ang:.2f}° "
              f"(respecto a +x)")

    if puntos:
        print("\n" + "=" * 70)
        print("CAMPO ELÉCTRICO TOTAL [N/C]")
        print("=" * 70)
        for k, p in enumerate(puntos, 1):
            E, partes = campo_en(cargas, p)
            magE = np.linalg.norm(E)
            if dim1:
                print(f"  P{k} = ({p[0]:.4f}) m : Ex = {E[0]:+.4e} N/C | "
                      f"|E| = {magE:.4e} N/C | sentido {sentido_1d(E[0])}")
            else:
                angE = math.degrees(math.atan2(E[1], E[0])) if magE > 0 else float("nan")
                print(f"  P{k} = ({p[0]:.4f}, {p[1]:.4f}) m : Ex = {E[0]:+.4e}, "
                      f"Ey = {E[1]:+.4e} N/C | |E| = {magE:.4e} N/C | "
                      f"ángulo = {angE:.2f}°")


# ----------------------------------------------------------------------------
# Visualización
# ----------------------------------------------------------------------------
def _dibujar_cargas(ax, cargas, idx=None):
    for k, c in enumerate(cargas):
        color = COLOR_POS if c.q > 0 else COLOR_NEG
        signo = "+" if c.q > 0 else "−"
        ax.scatter(*c.pos, s=380, c=color, edgecolors="k", zorder=5)
        ax.text(c.pos[0], c.pos[1], signo, color="white", ha="center",
                va="center", fontsize=14, fontweight="bold", zorder=6)
        marca = " (objetivo)" if k == idx else ""
        ax.annotate(f"{c.nombre}{marca}\n{c.q:.2e} C", c.pos,
                    textcoords="offset points", xytext=(0, 22), ha="center",
                    fontsize=8, zorder=7)


def _limites(cargas, puntos, margen=0.35):
    pts = [c.pos for c in cargas] + list(puntos)
    arr = np.array(pts)
    lo, hi = arr.min(axis=0), arr.max(axis=0)
    span = max(hi - lo)
    span = span if span > 0 else 1.0
    return lo - margen * span, hi + margen * span


def graficar_fuerzas(cargas, idx, modo, archivo=None, mostrar=True):
    """Cargas, fuerzas individuales y fuerza neta sobre la carga idx."""
    detalle, neta = fuerzas_sobre(cargas, idx)
    lo, hi = _limites(cargas, [])
    fig, ax = plt.subplots(figsize=(8, 6 if modo == 2 else 3.8))
    _dibujar_cargas(ax, cargas, idx)
    ci = cargas[idx]
    maxF = max([np.linalg.norm(F) for _, _, F in detalle] + [np.linalg.norm(neta)])
    esc = 0.25 * max(hi[0] - lo[0], 1e-9) / maxF if maxF > 0 else 1.0
    for k, (nombre, _, F) in enumerate(detalle):
        off = np.array([0, 0.03 * (hi[0] - lo[0]) * (k + 1)]) if modo == 1 else 0
        ax.annotate("", xy=ci.pos + off + F * esc, xytext=ci.pos + off,
                    arrowprops=dict(arrowstyle="->", color="tab:green", lw=2),
                    zorder=4)
        ax.text(*(ci.pos + off + F * esc), f" F({nombre}→{ci.nombre})",
                color="tab:green", fontsize=8)
    ax.annotate("", xy=ci.pos + neta * esc, xytext=ci.pos,
                arrowprops=dict(arrowstyle="-|>", color="k", lw=3), zorder=4)
    ax.text(*(ci.pos + neta * esc), " F neta", color="k", fontsize=9,
            fontweight="bold")
    ax.set_xlim(lo[0], hi[0])
    if modo == 2:
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_ylabel("y [m]")
    else:
        ax.set_ylim(-0.25 * (hi[0] - lo[0]), 0.25 * (hi[0] - lo[0]))
        ax.set_yticks([])
    ax.set_xlabel("x [m]")
    ax.set_title(f"Fuerzas sobre {ci.nombre} ({'1D' if modo == 1 else '2D'})\n"
                 "flechas verdes: fuerzas individuales; negra: fuerza neta "
                 "(longitudes a escala común)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if archivo:
        fig.savefig(archivo, dpi=150)
    if mostrar:
        plt.show()
    plt.close(fig)


def graficar_campo(cargas, puntos, modo, archivo=None, mostrar=True):
    """Mapa de intensidad |E| (escala log), líneas de campo y vectores en los
    puntos definidos por el usuario."""
    lo, hi = _limites(cargas, puntos, margen=0.5)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    n = 220
    xs = np.linspace(lo[0], hi[0], n)
    ys = np.linspace(lo[1], hi[1], n) if modo == 2 else np.linspace(-0.5, 0.5, n) * (hi[0] - lo[0]) * 0.6
    X, Y = np.meshgrid(xs, ys)
    Ex = np.zeros_like(X)
    Ey = np.zeros_like(X)
    for c in cargas:
        dx, dy = X - c.pos[0], Y - c.pos[1]
        r = np.hypot(dx, dy)
        r = np.maximum(r, 1e-3 * (hi[0] - lo[0]))  # evita singularidad en la malla
        Ex += K * c.q * dx / r**3
        Ey += K * c.q * dy / r**3
    mag = np.hypot(Ex, Ey)
    im = ax.pcolormesh(X, Y, np.log10(mag + 1e-30), cmap="viridis",
                       shading="auto", alpha=0.85)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("log10 |E|  [N/C]")
    ax.streamplot(X, Y, Ex, Ey, color="white", density=1.3, linewidth=0.7,
                  arrowsize=0.9)
    _dibujar_cargas(ax, cargas)

    # vectores en los puntos del usuario (longitud normalizada, color = punto)
    long_vec = 0.12 * (hi[0] - lo[0])
    for k, p in enumerate(puntos, 1):
        E, _ = campo_en(cargas, p)
        m = np.linalg.norm(E)
        u = E / m if m > 0 else E
        ax.scatter(*p, marker="s", s=60, c="yellow", edgecolors="k", zorder=6)
        ax.annotate("", xy=p + u * long_vec, xytext=p,
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=2.5), zorder=7)
        ax.annotate(f"P{k}: {m:.2e} N/C", p, textcoords="offset points",
                    xytext=(6, -14), fontsize=8, color="yellow", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55))
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(ys[0], ys[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Campo eléctrico del sistema\n"
                 "color: |E|; líneas blancas: líneas de campo;\n"
                 "flechas negras: dirección de E en Pk (largo normalizado)",
                 fontsize=10)
    fig.tight_layout()
    if archivo:
        fig.savefig(archivo, dpi=150)
    if mostrar:
        plt.show()
    plt.close(fig)


# ----------------------------------------------------------------------------
# Entrada de datos con validación
# ----------------------------------------------------------------------------
def leer_float(msg):
    while True:
        s = input(msg).strip().replace(",", ".")
        try:
            v = float(s)
            if math.isfinite(v):
                return v
        except ValueError:
            pass
        print("  ⚠ Ingresa un valor numérico válido.")


def leer_opcion(msg, opciones):
    while True:
        s = input(msg).strip()
        if s in opciones:
            return s
        print(f"  ⚠ Opciones válidas: {', '.join(opciones)}")


def leer_entero(msg, minimo, maximo):
    while True:
        s = input(msg).strip()
        if s.isdigit() and minimo <= int(s) <= maximo:
            return int(s)
        print(f"  ⚠ Ingresa un entero entre {minimo} y {maximo}.")


def modo_interactivo():
    print("=== Simulador de cargas puntuales: fuerzas y campo eléctrico ===")
    modo = int(leer_opcion("Dimensión del sistema (1 = 1D, 2 = 2D): ", ["1", "2"]))
    uq = leer_opcion(f"Unidad de carga {list(UNIDADES_CARGA)}: ", list(UNIDADES_CARGA))
    ul = leer_opcion(f"Unidad de longitud {list(UNIDADES_LONG)}: ", list(UNIDADES_LONG))
    fq, fl = UNIDADES_CARGA[uq], UNIDADES_LONG[ul]
    minimo = 2 if modo == 1 else 3
    n = leer_entero(f"Número de cargas (mínimo {minimo}, máximo 10): ", minimo, 10)

    cargas = []
    for i in range(1, n + 1):
        while True:
            q = leer_float(f"  q{i} [{uq}] (con signo, distinta de 0): ")
            if q != 0:
                break
            print("  ⚠ La carga no puede ser cero.")
        while True:
            x = leer_float(f"  x{i} [{ul}]: ")
            y = leer_float(f"  y{i} [{ul}]: ") if modo == 2 else 0.0
            pos = np.array([x, y]) * fl
            if any(np.linalg.norm(pos - c.pos) < EPS for c in cargas):
                print("  ⚠ Ya existe una carga en esa posición; elige otra.")
                continue
            break
        cargas.append(Carga(q * fq, pos, f"q{i}"))

    idx = leer_entero(f"¿Sobre qué carga calcular la fuerza? (1-{n}): ", 1, n) - 1

    npts = leer_entero("Número de puntos para el campo (mínimo 3, máximo 10): ", 3, 10)
    puntos = []
    for k in range(1, npts + 1):
        while True:
            x = leer_float(f"  Punto P{k}, x [{ul}]: ")
            y = leer_float(f"  Punto P{k}, y [{ul}]: ") if modo == 2 else 0.0
            p = np.array([x, y]) * fl
            if not campo_valido(cargas, p):
                print("  ⚠ El punto coincide con una carga: el campo no está definido.")
                continue
            puntos.append(p)
            break

    imprimir_resultados(cargas, idx, puntos, modo)
    graficar_fuerzas(cargas, idx, modo, archivo="fuerzas.png", mostrar=False)
    graficar_campo(cargas, puntos, modo, archivo="campo.png", mostrar=False)
    print("\nFiguras guardadas: fuerzas.png y campo.png")
    try:
        plt.switch_backend("TkAgg")
        graficar_fuerzas(cargas, idx, modo)
        graficar_campo(cargas, puntos, modo)
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Casos de prueba del reporte
# ----------------------------------------------------------------------------
def demo(carpeta="evidencia"):
    os.makedirs(carpeta, exist_ok=True)

    print("\n##### CASO 1 - UNA DIMENSIÓN #####")
    print("Datos: q1 = +2 µC en x = 0; q2 = -3 µC en x = 0.30 m. Fuerza sobre q1.")
    c1 = [Carga(2e-6, [0, 0], "q1"), Carga(-3e-6, [0.30, 0], "q2")]
    imprimir_resultados(c1, 0, [], 1)
    F_manual = K * 2e-6 * 3e-6 / 0.30**2
    print(f"  Verificación manual: F = k|q1 q2|/r² = {F_manual:.4f} N (atractiva, +x)")
    graficar_fuerzas(c1, 0, 1, f"{carpeta}/caso1_fuerzas_1D.png", mostrar=False)

    print("\n##### CASO 2 - DOS DIMENSIONES #####")
    print("Datos: q1 = +4 µC (0,0); q2 = -3 µC (0.40,0); q3 = +2 µC (0,0.30). "
          "Fuerza sobre q1.")
    c2 = [Carga(4e-6, [0, 0], "q1"), Carga(-3e-6, [0.40, 0], "q2"),
          Carga(2e-6, [0, 0.30], "q3")]
    imprimir_resultados(c2, 0, [], 2)
    F21 = K * 4e-6 * 3e-6 / 0.40**2
    F31 = K * 4e-6 * 2e-6 / 0.30**2
    Fn = math.hypot(F21, F31)
    print(f"  Verificación manual: F21 = {F21:.4f} N (+x), F31 = {F31:.4f} N (-y)")
    print(f"  |Fneta| = sqrt(F21² + F31²) = {Fn:.4f} N, "
          f"ángulo = {math.degrees(math.atan2(-F31, F21)):.2f}°")
    graficar_fuerzas(c2, 0, 2, f"{carpeta}/caso2_fuerzas_2D.png", mostrar=False)

    print("\n##### CASO 3 - CAMPO ELÉCTRICO #####")
    print("Mismas cargas del caso 2; puntos P1 = (0.20, 0.20), P2 = (0.60, 0.10), "
          "P3 = (-0.20, 0.20) m.")
    pts = [np.array([0.20, 0.20]), np.array([0.60, 0.10]), np.array([-0.20, 0.20])]
    imprimir_resultados(c2, 0, pts, 2)
    graficar_campo(c2, pts, 2, f"{carpeta}/caso3_campo.png", mostrar=False)
    print(f"\nFiguras guardadas en ./{carpeta}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true",
                    help="ejecuta los tres casos de prueba y guarda las figuras")
    args = ap.parse_args()
    if args.demo:
        demo()
    else:
        modo_interactivo()


if __name__ == "__main__":
    main()
