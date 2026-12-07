# Simulador de cargas eléctricas puntuales

**Proyecto final – Mecánica y Electromagnetismo (tercer parcial)**
**Integrante:** Indra Estefania Alvarez Muñoz (trabajo individual)  
**Grupo:** 2CV2

## Descripción
Programa en Python que modela cargas puntuales en 1D o 2D. Calcula las fuerzas
individuales y la fuerza neta sobre una carga elegida (ley de Coulomb y
superposición), el campo eléctrico total en puntos definidos por el usuario, y
genera visualizaciones (fuerzas, líneas de campo, mapa de intensidad y vectores).

## Lenguaje y librerías
Python 3.9+, `numpy`, `matplotlib`.

## Instalación
```bash
pip install -r requirements.txt
```

## Ejecución
```bash
python simulador.py          # modo interactivo
python simulador.py --demo   # corre los 3 casos del reporte; figuras en ./evidencia/
```

## Ejemplo de uso (interactivo)
```
Dimensión del sistema (1 = 1D, 2 = 2D): 1
Unidad de carga: uC      Unidad de longitud: m
Número de cargas: 2
  q1 [uC]: 2    x1 [m]: 0
  q2 [uC]: -3   x2 [m]: 0.3
¿Sobre qué carga calcular la fuerza? 1
Número de puntos para el campo: 3   (se piden las coordenadas de cada uno)
```
Resultado: F sobre q1 = +5.9933e-01 N, atractiva, sentido +x. Se guardan
`fuerzas.png` y `campo.png`.

## Modelo y unidades
- k = 8.99×10⁹ N·m²/C². Se aceptan C, mC, µC (`uC`), nC y m, cm, mm; todo se
  convierte a SI internamente. Resultados: fuerza en N, campo en N/C.
- Fuerza vectorial: F_i = Σ k q_i q_j (r_i − r_j)/|r_i − r_j|³ (el signo del
  producto q_i q_j da repulsión o atracción).
- Campo: E(P) = Σ k q_j (P − r_j)/|P − r_j|³, y F = qE.

## Estructura del repositorio
```
simulador.py              programa principal (modelo, validaciones, gráficas)
tests.py                  pruebas unitarias (python -m unittest tests -v)
requirements.txt          dependencias
evidencia/                figuras y capturas de los tres casos y de las validaciones
docs/Reporte_Proyecto_Final.pdf   reporte del proyecto
docs/build_reporte.py     script que regenera el reporte con los resultados reales
```

## Casos de prueba
`python simulador.py --demo` ejecuta: (1) 1D, q1 = +2 µC y q2 = −3 µC separadas
0.30 m; (2) 2D, tres cargas y fuerza sobre q1; (3) campo en tres puntos.
Los resultados y su interpretación están en el reporte.

## Validaciones
Entradas numéricas; mínimo 2 cargas (1D) o 3 (2D); no se permiten dos cargas en
la misma posición ni cargas nulas; no se calcula el campo sobre una carga; una
carga no ejerce fuerza sobre sí misma; mínimo 3 puntos de campo.

## Limitaciones
Cargas puntuales ideales (el campo diverge en r → 0), medio en vacío y
electrostática (cargas fijas, sin movimiento ni radiación).

## Herramientas de IA
Se usó Claude (Anthropic) como apoyo para diseñar y escribir el código, las
pruebas, este README y el borrador del reporte. Los resultados se ejecutaron y
se verificaron contra cálculos manuales (ver reporte).
