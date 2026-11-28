"""Comprobaciones con casos de resultado conocido. Uso: python pruebas_validar.py"""
import itertools
import unittest

import numpy as np
import pandas as pd

import validar_mapa as v

HOY = pd.Timestamp("2026-11-28")


def mundo(cambios=None, semilla=3):
    """3 instrumentos por categoría; categorías vecinas del anillo se parecen."""
    cambios = cambios or {}
    rng = np.random.default_rng(semilla)
    dias = pd.bdate_range(v.INICIO_DESCARGA, HOY - pd.Timedelta(days=1))
    k = len(v.ANILLO)
    base = rng.normal(0, 0.008, (len(dias), k))
    factor = base + 0.8 * np.roll(base, 1, 1) + 0.8 * np.roll(base, -1, 1)
    filas, precios = [], {}
    for j, c in enumerate(v.ANILLO):
        for i in range(3):
            t = f"A{j}_{i}"
            r = factor[:, cambios.get(t, j)] + rng.normal(0, 0.004, len(dias))
            filas.append([c, t, "volumen", 0])
            precios[t] = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(r)),
                                       "Volume": 1e6 * (3 - i)}, index=dias)
    return pd.DataFrame(filas, columns=["categoria", "ticker", "tipo", "invertir"]), precios


class Anillo(unittest.TestCase):
    def test_optimo_exacto_igual_que_fuerza_bruta(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            m = rng.uniform(-1, 1, (7, 7))
            m = (m + m.T) / 2
            bruto = max(v.puntuar(m, (0, *p)) for p in itertools.permutations(range(1, 7)))
            orden = v.mejor_anillo(m)
            self.assertEqual(sorted(orden), list(range(7)))
            self.assertAlmostEqual(v.puntuar(m, orden), bruto)

    def test_orden_correcto_pasa_y_desordenado_no(self):
        res, rend = v.analizar(*mundo(), HOY)
        for p in v.PERIODOS:
            self.assertTrue(res["anillo"][p]["pasa"], p)
        malo = [v.ANILLO[i] for i in (0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11)]
        m = res["matriz"]["Total"].loc[malo, malo]
        self.assertFalse(v.evaluar_anillo(m)["pasa"])


class Cohesion(unittest.TestCase):
    def test_categorias_limpias_pasan(self):
        res, _ = v.analizar(*mundo(), HOY)
        self.assertEqual(set(res["final"].values()), {"PASA"})

    def test_detecta_instrumento_mal_colocado(self):
        res, _ = v.analizar(*mundo({"A2_2": 8}), HOY)
        for p in v.SEPARADOS:
            mal = {a["ticker"]: a for a in res["activos"][p] if a["margen"] < 0}
            self.assertIn("A2_2", mal)
            self.assertEqual(mal["A2_2"]["alternativa"], v.ANILLO[8])

    def test_veredicto_combinado(self):
        self.assertEqual(v.veredicto_final(["PASA", "PASA"]), "PASA")
        self.assertEqual(v.veredicto_final(["PASA", "DUDOSA"]), "DUDOSA")
        self.assertEqual(v.veredicto_final(["PASA", "FALLA"]), "FALLA")
        self.assertEqual(v.veredicto_final(["FALLA", "SIN MUESTRA"]), "SIN MUESTRA")


class Filtros(unittest.TestCase):
    def test_duplicado_conserva_el_mas_liquido(self):
        u, p = mundo()
        p["A0_2"] = p["A0_0"].assign(Volume=9e6)
        res, _ = v.analizar(u, p, HOY)
        self.assertEqual(res["estado"].loc["A0_0", "estado"], "duplicado")
        self.assertEqual(res["estado"].loc["A0_0", "duplica_a"], "A0_2")

    def test_liquidez_historia_efectivo_antiguedad(self):
        u, p = mundo()
        p["A0_0"] = p["A0_0"].assign(Volume=10.0)
        p["A1_0"] = p["A1_0"].loc["2024-06-01":]
        p["A2_0"] = p["A2_0"].assign(Close=100 + np.arange(len(p["A2_0"])) * 0.001)
        p["A3_0"] = p["A3_0"].loc[:"2026-10-01"]
        del p["A4_0"]
        e = v.analizar(u, p, HOY)[0]["estado"]["estado"]
        self.assertEqual([e[f"A{i}_0"] for i in range(5)],
                         ["poco líquido", "historia corta", "efectivo", "sin datos recientes", "sin datos"])

    def test_volumen_cripto_ya_en_dolares(self):
        u, p = mundo()
        u.loc[0, "ticker"] = "X-USD"
        p["X-USD"] = p.pop("A0_0").assign(Volume=5e7)
        self.assertEqual(v.analizar(u, p, HOY)[0]["estado"].loc["X-USD", "estado"], "poco líquido")

    def test_semana_sin_terminar_fuera(self):
        u, p = mundo()
        miercoles = pd.Timestamp("2026-11-25")
        tabla, _ = v.semanales(u, p, miercoles)
        self.assertEqual(tabla.index[-1], pd.Timestamp("2026-11-20"))

    def test_divisa_invertida(self):
        u, p = mundo()
        u.loc[0, "invertir"] = 1
        tabla, _ = v.semanales(u, p, HOY)
        self.assertAlmostEqual(tabla["A0_0"].iloc[-1], 1 / p["A0_0"]["Close"].iloc[-1])

    def test_divisa_al_contado_cuenta_e_indice_no(self):
        u, p = mundo()
        u.loc[0, ["ticker", "tipo"]] = ["XXX=X", "precio"]
        u.loc[3, ["ticker", "tipo"]] = ["^IDX", "precio"]
        p["XXX=X"], p["^IDX"] = p.pop("A0_0"), p.pop("A1_0")
        e = v.analizar(u, p, HOY)[0]["estado"]["estado"]
        self.assertEqual((e["XXX=X"], e["^IDX"]), ("apto", "solo precio"))

    def test_categoria_vacia_impide_aprobar(self):
        u, p = mundo()
        for i in range(3):
            del p[f"A7_{i}"]
        res, _ = v.analizar(u, p, HOY)
        self.assertEqual(res["ausentes"], [v.ANILLO[7]])
        self.assertIn("NO PASA", v.informe(res, HOY))


class Integracion(unittest.TestCase):
    def test_universo_real_y_demo(self):
        u = v.cargar_universo(v.AQUI / "universo.csv")
        self.assertEqual(set(u["categoria"]), set(v.ANILLO) | {v.OBSERVACION})
        res, _ = v.analizar(u, v.datos_demo(u, HOY), HOY)
        texto = v.informe(res, HOY, demo=True)
        for parte in ("DATOS SIMULADOS", "## 1.", "## 2.", "## 3.", "## 4.", "## 5."):
            self.assertIn(parte, texto)

    def test_descarga_por_lotes_con_fallo(self):
        import yfinance as yf
        u, p = mundo()
        llamadas = []

        def falso(grupo, **k):
            llamadas.append(list(grupo))
            if len(llamadas) == 1:
                raise RuntimeError("límite")
            return pd.concat({s: p[s] for s in grupo if s != "A5_0"}, axis=1)

        original, dormir = yf.download, v.time.sleep
        yf.download, v.time.sleep = falso, lambda s: None
        try:
            salida = v.descargar(list(u["ticker"]), lote=10)
        finally:
            yf.download, v.time.sleep = original, dormir
        self.assertEqual(sorted(salida), sorted(set(u["ticker"]) - {"A5_0"}))


if __name__ == "__main__":
    unittest.main()
