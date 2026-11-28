"""Prueba final de la versión 2 con 2018-2021, un periodo no usado para diseñarla.

Categorías, instrumentos y orden están congelados en congelado_v2.csv.
Los umbrales son los de validar_mapa.py, sin cambios.

Uso:  python validar_holdout.py [--demo]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import validar_mapa as v

AQUI = Path(__file__).resolve().parent
FIN = pd.Timestamp("2022-01-01")
PERIODOS = {"2018-2019": ("2018-01-01", "2019-12-31"),
            "2020-2021": ("2020-01-01", "2021-12-31"),
            "Total": ("2018-01-01", "2021-12-31")}
SEPARADOS = ("2018-2019", "2020-2021")
DESCARGA_MINIMA = 0.90

# Resultado en el periodo de diseño (2022 a nov-2026): optimista, porque se ajustó con él
DISENO = {"Tecnología": "PASA", "EE.UU.": "PASA", "Defensivos": "DUDOSA", "Europa y Japón": "PASA",
          "Emergentes": "FALLA", "China": "PASA", "Metales": "PASA", "Energía": "PASA",
          "Cripto": "PASA", "Divisas": "PASA", "Tipos": "PASA", "Crédito": "DUDOSA"}

# Regla de decisión fijada antes de ver 2018-2021. Es la última ronda.
REGLA = """- Si el anillo pasa en los dos periodos: las posiciones quedan fijas y respaldadas por los datos.
- Si no pasa: las posiciones quedan fijas igualmente, como convención de lectura, sin afirmar que reflejan correlación.
- Una categoría que FALLA se mantiene, marcada como heterogénea en el panel.
- No se vuelve a reorganizar con estos datos."""


def configurar():
    v.PERIODOS, v.SEPARADOS, v.INICIO_DESCARGA = PERIODOS, SEPARADOS, "2017-11-01"


def cargar(ruta=AQUI / "congelado_v2.csv"):
    u = pd.read_csv(ruta).sort_values("posicion", kind="stable")
    if not u["ticker"].is_unique or u["categoria"].nunique() != 12:
        raise SystemExit("congelado_v2.csv alterado: deben ser 12 categorías sin repetidos")
    return u


def analizar(u, precios):
    configurar()
    _, rend = v.semanales(u, precios, FIN)
    total = v.corte(rend, "Total")
    cob = {s: float(total[s].notna().mean()) if s in total else 0.0 for s in u["ticker"]}
    orden = list(dict.fromkeys(u["categoria"]))
    grupos = {c: [s for s in u.loc[u["categoria"] == c, "ticker"] if cob[s] >= v.COBERTURA]
              for c in orden}
    vacias = [c for c, l in grupos.items() if not l]
    if vacias:
        raise SystemExit(f"Categorías sin datos en 2018-2021: {vacias}")
    res = {"orden": orden, "grupos": grupos, "fuera": [s for s in cob if cob[s] < v.COBERTURA],
           "cohesion": {}, "matriz": {}, "anillo": {}}
    for p in PERIODOS:
        r = v.corte(rend, p)
        res["cohesion"][p], _ = v.cohesion(v.correlacion(r), grupos)
        res["matriz"][p] = v.matriz_categorias(r, grupos, orden)
        res["anillo"][p] = v.evaluar_anillo(res["matriz"][p])
    res["final"] = {c: v.veredicto_final([res["cohesion"][p][c]["veredicto"] for p in SEPARADOS])
                    for c in orden}
    res["pasa"] = all(res["anillo"][p]["pasa"] for p in SEPARADOS)
    res["cruzado"] = v.cruzado(res["matriz"])
    return res, rend


def informe(res, demo=False):
    num, tabla = v.num, v.tabla
    s = ["# Prueba final de la versión 2 — datos 2018-2021"]
    if demo:
        s.append("**DATOS SIMULADOS: no sirven para decidir nada.**")
    cuenta = pd.Series(res["final"]).value_counts()
    s.append(f"**Orden del anillo: {'PASA' if res['pasa'] else 'NO PASA'}.** Categorías: "
             + ", ".join(f"{n} {k}" for k, n in cuenta.items()) + ".")
    s.append("## Regla de decisión (fijada de antemano)\n\n" + REGLA)
    s.append("## 1. Categorías")
    filas = []
    for c in res["orden"]:
        celdas = [c, len(res["grupos"][c])]
        for p in SEPARADOS:
            d = res["cohesion"][p][c]
            celdas.append(f"{num(d['dentro'])} / {num(d['fuera'])} {d['rival']}")
        filas.append(celdas + [f"**{res['final'][c]}**", DISENO[c]])
    s.append(tabla(["Categoría", "N", *[f"{p}: dentro / rival" for p in SEPARADOS],
                    "2018-2021", "Diseño"], filas))
    s.append("## 2. Anillo")
    s.append(tabla(["Periodo", "Tu orden", "Azar", "Óptimo", "Percentil", "Mejora capturada", "¿Pasa?"], [
        [p, num(a["propuesto"]), num(a["azar"]), num(a["optimo"]), num(a["percentil"], 1),
         "—" if pd.isna(a["ganancia"]) else f"{a['ganancia']:.0%}", "Sí" if a["pasa"] else "No"]
        for p, a in res["anillo"].items()]))
    for p, a in res["anillo"].items():
        s.append(f"- Óptimo {p}: " + " → ".join(a["orden_optimo"]))
    s.append("## 3. Uniones entre vecinos")
    o, filas = res["orden"], []
    for i, c in enumerate(o):
        d = o[(i + 1) % len(o)]
        x = [res["matriz"][p].loc[c, d] for p in SEPARADOS]
        aviso = "cambia de signo" if x[0] * x[1] < 0 else "débil" if min(x) < 0.2 else ""
        filas.append([f"{c} — {d}", *[num(y) for y in x], aviso])
    s.append(tabla(["Unión", *SEPARADOS, "Aviso"], filas))
    s.append("## 4. Sin historia suficiente\n\n" + (", ".join(res["fuera"]) or "Ninguno."))
    return "\n\n".join(s) + "\n"


def descargar(u):
    import yfinance as yf

    configurar()
    original = yf.download

    def acotada(*a, **k):
        return original(*a, end=FIN.strftime("%Y-%m-%d"), **k)

    yf.download = acotada
    try:
        return v.descargar(list(u["ticker"]))
    finally:
        yf.download = original


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    demo = "--demo" in argv
    configurar()
    u = cargar()
    if demo:
        precios = v.datos_demo(u.assign(categoria="OBS"), FIN)
    else:
        precios = descargar(u)
        faltan = sorted(set(u["ticker"]) - set(precios))
        if faltan:
            print("Sin datos: " + ", ".join(faltan), file=sys.stderr)
        if len(precios) < DESCARGA_MINIMA * len(u):
            raise SystemExit(f"Solo llegaron {len(precios)} de {len(u)}. Reintenta más tarde.")
    res, rend = analizar(u, precios)
    texto = informe(res, demo)
    salida = AQUI / "salida_holdout"
    salida.mkdir(exist_ok=True)
    (salida / "informe_2018_2021.md").write_text(texto, encoding="utf-8")
    rend.to_csv(salida / "rentabilidades_2018_2021.csv")
    resumen = os.environ.get("GITHUB_STEP_SUMMARY")
    if resumen:
        with open(resumen, "a", encoding="utf-8") as f:
            f.write(texto)
    print(texto)


if __name__ == "__main__":
    main()
