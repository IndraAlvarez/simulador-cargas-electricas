"""Pruebas unitarias del simulador (python -m unittest tests -v)."""
import math
import unittest

import numpy as np

from simulador import K, Carga, campo_en, campo_valido, fuerzas_sobre, sentido_1d


class TestFisica(unittest.TestCase):
    def test_coulomb_1d_magnitud_y_sentido(self):
        cs = [Carga(2e-6, [0, 0], "q1"), Carga(-3e-6, [0.3, 0], "q2")]
        _, F = fuerzas_sobre(cs, 0)
        self.assertAlmostEqual(F[0], K * 2e-6 * 3e-6 / 0.3**2, places=6)
        self.assertGreater(F[0], 0)               # atracción: q1 va hacia +x
        self.assertIn("+x", sentido_1d(F[0]))

    def test_repulsion_cargas_iguales(self):
        cs = [Carga(1e-6, [0, 0], "a"), Carga(1e-6, [1, 0], "b")]
        self.assertLess(fuerzas_sobre(cs, 0)[1][0], 0)
        self.assertGreater(fuerzas_sobre(cs, 1)[1][0], 0)

    def test_tercera_ley_de_newton(self):
        cs = [Carga(4e-6, [0, 0], "a"), Carga(-3e-6, [0.4, 0.1], "b")]
        Fa = fuerzas_sobre(cs, 0)[1]
        Fb = fuerzas_sobre(cs, 1)[1]
        np.testing.assert_allclose(Fa, -Fb, rtol=1e-12)

    def test_sin_autofuerza(self):
        cs = [Carga(1e-6, [0, 0], "a"), Carga(1e-6, [1, 0], "b")]
        detalle, _ = fuerzas_sobre(cs, 0)
        self.assertEqual([d[0] for d in detalle], ["b"])

    def test_superposicion_2d(self):
        cs = [Carga(4e-6, [0, 0], "q1"), Carga(-3e-6, [0.4, 0], "q2"),
              Carga(2e-6, [0, 0.3], "q3")]
        _, F = fuerzas_sobre(cs, 0)
        self.assertAlmostEqual(F[0], K * 4e-6 * 3e-6 / 0.4**2, places=6)
        self.assertAlmostEqual(F[1], -K * 4e-6 * 2e-6 / 0.3**2, places=6)

    def test_relacion_F_igual_qE(self):
        cs = [Carga(4e-6, [0, 0], "q1"), Carga(-3e-6, [0.4, 0], "q2"),
              Carga(2e-6, [0, 0.3], "q3")]
        _, F = fuerzas_sobre(cs, 0)
        E, _ = campo_en(cs[1:], cs[0].pos)       # campo de las demás en q1
        np.testing.assert_allclose(F, cs[0].q * E, rtol=1e-12)

    def test_campo_carga_unica(self):
        c = [Carga(1e-6, [0, 0], "q")]
        E, _ = campo_en(c, np.array([0.5, 0.0]))
        self.assertAlmostEqual(E[0], K * 1e-6 / 0.25, places=6)
        self.assertAlmostEqual(E[1], 0.0)

    def test_campo_apunta_hacia_carga_negativa(self):
        c = [Carga(-1e-6, [0, 0], "q")]
        E, _ = campo_en(c, np.array([0.5, 0.0]))
        self.assertLess(E[0], 0)

    def test_punto_en_carga_no_valido(self):
        c = [Carga(1e-6, [0, 0], "q")]
        self.assertFalse(campo_valido(c, np.array([0.0, 0.0])))
        self.assertTrue(campo_valido(c, np.array([0.1, 0.0])))

    def test_escala_inversa_cuadrado(self):
        a = [Carga(1e-6, [0, 0], "a"), Carga(1e-6, [1, 0], "b")]
        b = [Carga(1e-6, [0, 0], "a"), Carga(1e-6, [2, 0], "b")]
        Fa = np.linalg.norm(fuerzas_sobre(a, 0)[1])
        Fb = np.linalg.norm(fuerzas_sobre(b, 0)[1])
        self.assertTrue(math.isclose(Fa / Fb, 4.0, rel_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
