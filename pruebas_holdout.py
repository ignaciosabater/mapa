"""Comprobaciones de la prueba final. Uso: python pruebas_holdout.py"""
import unittest

import numpy as np
import pandas as pd

import validar_holdout as h
import validar_mapa as v


def mundo(u, semilla=5):
    """Cada categoría se parece a sus vecinas del anillo congelado."""
    rng = np.random.default_rng(semilla)
    dias = pd.bdate_range("2017-11-01", "2021-12-31")
    base = rng.normal(0, 0.008, (len(dias), 12))
    factor = base + 0.8 * np.roll(base, 1, 1) + 0.8 * np.roll(base, -1, 1)
    salida = {}
    for f in u.itertuples():
        r = factor[:, f.posicion] + rng.normal(0, 0.004, len(dias))
        c = 100 * np.exp(np.cumsum(-r if f.invertir else r))
        salida[f.ticker] = pd.DataFrame({"Close": c, "Volume": 1e6}, index=dias)
    return salida


class Final(unittest.TestCase):
    def test_lista_congelada(self):
        u = h.cargar()
        self.assertEqual(len(u), 128)
        self.assertEqual(list(dict.fromkeys(u["categoria"])), list(h.DISENO))

    def test_resultado_conocido(self):
        u = h.cargar()
        res, _ = h.analizar(u, mundo(u))
        self.assertTrue(res["pasa"])
        self.assertEqual(set(res["final"].values()), {"PASA"})

    def test_anillo_mal_ordenado_no_pasa(self):
        u = h.cargar()
        precios = mundo(u)
        nuevo = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]
        desordenado = u.assign(posicion=u["posicion"].map(lambda i: nuevo.index(i))).sort_values("posicion")
        self.assertFalse(h.analizar(desordenado, precios)[0]["pasa"])

    def test_historia_corta_fuera_y_sin_datos_posteriores(self):
        u = h.cargar()
        precios = mundo(u)
        precios["SOL-USD"] = precios["SOL-USD"].loc["2020-06-01":]
        despues = precios["QQQ"].tail(5).set_axis(pd.bdate_range("2022-01-03", periods=5))
        precios["QQQ"] = pd.concat([precios["QQQ"], despues])
        res, rend = h.analizar(u, precios)
        self.assertEqual(res["fuera"], ["SOL-USD"])
        self.assertLess(rend.index[-1], h.FIN)

    def test_umbrales_sin_cambios(self):
        self.assertEqual((v.MARGEN_COHESION, v.PERCENTIL_ANILLO, v.GANANCIA_ANILLO, v.COBERTURA),
                         (0.05, 95.0, 0.70, 0.80))

    def test_informe_y_descarga_acotada(self):
        import yfinance as yf
        u = h.cargar()
        precios, finales = mundo(u), []

        def falso(grupo, **k):
            finales.append(k.get("end"))
            return pd.concat({s: precios[s] for s in grupo}, axis=1)

        original, dormir = yf.download, v.time.sleep
        yf.download, v.time.sleep = falso, lambda s: None
        try:
            datos = h.descargar(u)
        finally:
            yf.download, v.time.sleep = original, dormir
        self.assertEqual(set(finales), {"2022-01-01"})
        texto = h.informe(h.analizar(u, datos)[0])
        for parte in ("Regla de decisión", "## 1.", "## 2.", "## 3.", "## 4."):
            self.assertIn(parte, texto)


if __name__ == "__main__":
    unittest.main()
