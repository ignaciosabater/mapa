"""Prueba de las 12 categorías del mapa de liquidez con correlaciones semanales.

Uso:  python validar_mapa.py            (descarga de Yahoo)
Salida: carpeta salida/ y, en GitHub Actions, el resumen de la ejecución.

Los criterios de abajo se fijaron ANTES de ver datos reales. No los cambies
después de leer el resultado: dejaría de ser una prueba.
"""
import csv
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent

# Orden propuesto del anillo, en sentido horario desde las 12
ANILLO = ["Tecnología", "EE.UU. amplio", "Europa y Japón", "Emergentes",
          "Industria y materiales", "Energía", "Metales preciosos", "Divisas y efectivo",
          "Defensivos y tipos", "Deuda pública", "Crédito", "Cripto"]
OBSERVACION = "OBS"

# --- criterios fijados de antemano ---
INICIO_DESCARGA = "2021-11-01"
PERIODOS = {"2022": ("2022-01-01", "2022-12-31"),
            "2023-hoy": ("2023-01-01", None),
            "Total": ("2022-01-01", None)}
SEPARADOS = ("2022", "2023-hoy")
LIQUIDEZ_MIN = {"etf": 5e6, "cripto": 100e6}   # mediana diaria en USD, 63 sesiones
COBERTURA = 0.80              # semanas con dato necesarias
VOL_EFECTIVO = 0.02           # volatilidad anual por debajo: efectivo, sin correlación
DUPLICADO = 0.97              # correlación semanal a partir de la cual son lo mismo
MARGEN_COHESION = 0.05
PERCENTIL_ANILLO = 95.0
GANANCIA_ANILLO = 0.70
ORDENES_ALEATORIOS = 200_000
MAX_DIAS_SIN_DATOS = 10
COBERTURA_DESCARGA = 0.80


def cargar_universo(ruta):
    u = pd.read_csv(ruta)
    if not u["ticker"].is_unique:
        raise SystemExit("universo.csv: hay tickers repetidos")
    desconocidas = set(u["categoria"]) - set(ANILLO) - {OBSERVACION}
    if desconocidas:
        raise SystemExit(f"universo.csv: categorías desconocidas {sorted(desconocidas)}")
    if not set(u["tipo"]) <= {"volumen", "precio"}:
        raise SystemExit("universo.csv: tipo debe ser 'volumen' o 'precio'")
    return u


def descargar(simbolos, lote=40):
    import yfinance as yf

    salida, pendientes = {}, list(simbolos)
    for intento in range(3):
        if not pendientes:
            break
        if intento:
            time.sleep(30 * intento)
        for i in range(0, len(pendientes), lote):
            grupo = pendientes[i:i + lote]
            try:
                bruto = yf.download(grupo, start=INICIO_DESCARGA, interval="1d", auto_adjust=True,
                                    group_by="ticker", progress=False, threads=False)
            except Exception as e:  # noqa: BLE001
                print(f"Aviso Yahoo (intento {intento + 1}): {e}", file=sys.stderr)
                continue
            for s in grupo:
                try:
                    df = bruto[s][["Close", "Volume"]].dropna(subset=["Close"])
                except KeyError:
                    continue
                if len(df) >= 30:
                    salida[s] = df
            time.sleep(2)
        pendientes = [s for s in pendientes if s not in salida]
    return salida


def semanales(universo, precios, hoy):
    """Cierres semanales (viernes) de semanas terminadas y su rentabilidad."""
    cierres = {}
    for f in universo.itertuples():
        df = precios.get(f.ticker)
        if df is None:
            continue
        c = df["Close"][df["Close"] > 0].sort_index()
        c = c[~c.index.duplicated(keep="last")]
        c = c[c.index < hoy]
        if f.invertir:
            c = 1 / c
        if len(c):
            cierres[f.ticker] = c
    tabla = pd.DataFrame(cierres).sort_index().resample("W-FRI").last()
    tabla = tabla[tabla.index < hoy]
    rend = tabla.pct_change(fill_method=None)
    # cotizaciones de divisas con errores evidentes
    for f in universo.itertuples():
        if f.ticker.endswith("=X") and f.ticker in rend:
            rend.loc[rend[f.ticker].abs() > 0.20, f.ticker] = np.nan
    return tabla, rend


def corte(rend, periodo):
    ini, fin = PERIODOS[periodo]
    return rend.loc[ini:fin]


def filtrar(universo, precios, rend, hoy):
    """Estado de cada candidato: apto, o motivo por el que no entra en la prueba."""
    total = corte(rend, "Total")
    filas = []
    for f in universo.itertuples():
        fila = {"categoria": f.categoria, "ticker": f.ticker, "tipo": f.tipo,
                "liquidez_usd": np.nan, "cobertura": 0.0, "volatilidad": np.nan,
                "estado": "apto", "duplica_a": ""}
        filas.append(fila)
        df = precios.get(f.ticker)
        if df is None or f.ticker not in total:
            fila["estado"] = "sin datos"
            continue
        df = df[df.index < hoy]
        if not len(df) or (hoy - df.index[-1]).days > MAX_DIAS_SIN_DATOS:
            fila["estado"] = "sin datos recientes"
            continue
        r = total[f.ticker]
        fila["cobertura"] = float(r.notna().mean()) if len(r) else 0.0
        fila["volatilidad"] = float(r.std() * np.sqrt(52))
        cripto = f.ticker.endswith("-USD")
        if f.tipo == "volumen":
            ult = df.tail(63)
            # en cripto Yahoo ya da el volumen en dólares
            nominal = ult["Volume"] if cripto else ult["Volume"] * ult["Close"]
            nominal = nominal[nominal > 0]
            fila["liquidez_usd"] = float(nominal.median()) if len(nominal) >= 40 else 0.0
        if f.tipo == "volumen" and fila["liquidez_usd"] < LIQUIDEZ_MIN["cripto" if cripto else "etf"]:
            fila["estado"] = "poco líquido"
        elif fila["cobertura"] < COBERTURA:
            fila["estado"] = "historia corta"
        elif fila["volatilidad"] < VOL_EFECTIVO:
            fila["estado"] = "efectivo"
        elif f.tipo == "precio" and not f.ticker.endswith("=X"):
            # las divisas al contado sí cuentan: son el mercado real; los índices son referencia
            fila["estado"] = "solo precio"
    estado = pd.DataFrame(filas).set_index("ticker")
    quitar_duplicados(estado, total)
    return estado


def quitar_duplicados(estado, total):
    """Dentro de cada categoría, de dos casi idénticos queda el más líquido."""
    for cat in ANILLO:
        aptos = estado[(estado["categoria"] == cat) & (estado["estado"] == "apto")]
        elegidos = []
        for s in aptos.sort_values("liquidez_usd", ascending=False).index:
            gemelo = next((e for e in elegidos if total[s].corr(total[e]) >= DUPLICADO), None)
            if gemelo:
                estado.loc[s, ["estado", "duplica_a"]] = ["duplicado", gemelo]
            else:
                elegidos.append(s)


def miembros(estado):
    aptos = estado[estado["estado"] == "apto"]
    m = {c: list(aptos[aptos["categoria"] == c].index) for c in ANILLO}
    return {c: v for c, v in m.items() if v}


def correlacion(rend):
    return rend.corr(min_periods=max(26, int(COBERTURA * len(rend))))


def cohesion(corr, grupos):
    """Por categoría: parecido interno frente a la categoría ajena más parecida."""
    por_cat, por_activo = {}, []
    for c, lista in grupos.items():
        if len(lista) < 2:
            por_cat[c] = {"veredicto": "SIN MUESTRA", "dentro": np.nan, "fuera": np.nan,
                          "rival": "", "margen": np.nan, "n": len(lista)}
            continue
        dentro, fuera = [], {d: [] for d in grupos if d != c}
        for s in lista:
            propia = corr.loc[s, [x for x in lista if x != s]].mean()
            ajenas = {d: corr.loc[s, grupos[d]].mean() for d in fuera}
            dentro.append(propia)
            for d, v in ajenas.items():
                fuera[d].append(v)
            validas = {d: v for d, v in ajenas.items() if pd.notna(v)}
            if validas and pd.notna(propia):
                d = max(validas, key=validas.get)
                por_activo.append({"ticker": s, "categoria": c, "propia": propia,
                                   "alternativa": d, "ajena": validas[d],
                                   "margen": propia - validas[d]})
        medias = pd.Series({d: pd.Series(v).mean() for d, v in fuera.items()}).dropna()
        interior = pd.Series(dentro).mean()
        if medias.empty or pd.isna(interior):
            por_cat[c] = {"veredicto": "SIN MUESTRA", "dentro": interior, "fuera": np.nan,
                          "rival": "", "margen": np.nan, "n": len(lista)}
            continue
        rival = medias.idxmax()
        margen = interior - medias[rival]
        veredicto = "PASA" if margen >= MARGEN_COHESION else "DUDOSA" if margen >= 0 else "FALLA"
        por_cat[c] = {"veredicto": veredicto, "dentro": interior, "fuera": medias[rival],
                      "rival": rival, "margen": margen, "n": len(lista)}
    return por_cat, por_activo


def veredicto_final(veredictos):
    if "SIN MUESTRA" in veredictos:
        return "SIN MUESTRA"
    if "FALLA" in veredictos:
        return "FALLA"
    return "PASA" if all(v == "PASA" for v in veredictos) else "DUDOSA"


def matriz_categorias(rend, grupos, orden):
    compuesto = pd.DataFrame({c: rend[grupos[c]].mean(axis=1) for c in orden})
    return compuesto.corr(min_periods=26)


def puntuar(m, orden):
    return float(np.mean([m[orden[i], orden[(i + 1) % len(orden)]] for i in range(len(orden))]))


def mejor_anillo(m):
    """Orden circular de máxima correlación entre vecinos (exacto, Held-Karp)."""
    n = len(m)
    dp = np.full((1 << n, n), -np.inf)
    previo = np.zeros((1 << n, n), dtype=int)
    dp[1, 0] = 0.0
    for mascara in range(1, 1 << n, 2):
        for j in range(n):
            if dp[mascara, j] == -np.inf:
                continue
            for k in range(1, n):
                if mascara >> k & 1:
                    continue
                nueva, valor = mascara | 1 << k, dp[mascara, j] + m[j, k]
                if valor > dp[nueva, k]:
                    dp[nueva, k], previo[nueva, k] = valor, j
    lleno = (1 << n) - 1
    fin = max(range(1, n), key=lambda j: dp[lleno, j] + m[j, 0])
    orden, mascara = [], lleno
    while fin:
        orden.append(fin)
        mascara, fin = mascara ^ (1 << fin), previo[mascara, fin]
    orden = [0] + orden[::-1]
    if n > 2 and orden[1] > orden[-1]:      # mismo anillo: mostrarlo en sentido horario
        orden = [0] + orden[:0:-1]
    return orden


def ordenes_aleatorios(m, cuantos, semilla=7):
    rng = np.random.default_rng(semilla)
    n, partes = len(m), []
    for i in range(0, cuantos, 20_000):
        p = np.argsort(rng.random((min(20_000, cuantos - i), n)), axis=1)
        partes.append(m[p, np.roll(p, -1, axis=1)].mean(axis=1))
    return np.concatenate(partes)


def evaluar_anillo(matriz):
    m = matriz.to_numpy()
    if np.isnan(m).any():
        raise SystemExit("Faltan correlaciones entre categorías: no se puede evaluar el anillo")
    propio = list(range(len(m)))
    azar = ordenes_aleatorios(m, ORDENES_ALEATORIOS)
    optimo = mejor_anillo(m)
    p, o, media = puntuar(m, propio), puntuar(m, optimo), float(azar.mean())
    ganancia = (p - media) / (o - media) if o - media > 1e-9 else np.nan
    percentil = float((azar < p - 1e-12).mean() * 100)
    return {"propuesto": p, "optimo": o, "azar": media, "percentil": percentil,
            "ganancia": ganancia, "orden_optimo": [matriz.index[i] for i in optimo],
            "pasa": bool(percentil >= PERCENTIL_ANILLO and ganancia >= GANANCIA_ANILLO)}


def cruzado(matrices):
    """¿El orden óptimo de un periodo supera a tu orden fijo en el otro?"""
    salida = []
    for origen, destino in (SEPARADOS, SEPARADOS[::-1]):
        a, b = matrices[origen], matrices[destino]
        m = b.to_numpy()
        orden = mejor_anillo(a.to_numpy())
        salida.append({"origen": origen, "destino": destino,
                       "optimo_ajeno": puntuar(m, orden),
                       "propuesto": puntuar(m, list(range(len(m))))})
    return salida


def vecinos(estado, rend, grupos):
    """Categoría más parecida a cada instrumento en observación, solo precio o descartado por efectivo."""
    total = corte(rend, "Total")
    compuesto = pd.DataFrame({c: total[v].mean(axis=1) for c, v in grupos.items()})
    salida = []
    for s, f in estado.iterrows():
        observado = f["categoria"] == OBSERVACION and f["estado"] == "apto"
        if not (observado or f["estado"] == "solo precio"):
            continue
        r = compuesto.corrwith(total[s]).dropna()
        if len(r):
            salida.append({"ticker": s, "categoria": f["categoria"],
                           "cercana": r.idxmax(), "r": float(r.max())})
    return salida


def analizar(universo, precios, hoy):
    _, rend = semanales(universo, precios, hoy)
    if len(corte(rend, "2022")) < 45:
        raise SystemExit("Los datos no cubren 2022: no se puede hacer la prueba")
    estado = filtrar(universo, precios, rend, hoy)
    grupos = miembros(estado)
    if len(grupos) < 4:
        raise SystemExit("Menos de 4 categorías con datos: revisa la descarga")
    orden = [c for c in ANILLO if c in grupos]
    res = {"estado": estado, "grupos": grupos, "orden": orden,
           "ausentes": [c for c in ANILLO if c not in grupos],
           "cohesion": {}, "activos": {}, "anillo": {}, "matriz": {}}
    for p in PERIODOS:
        r = corte(rend, p)
        res["cohesion"][p], res["activos"][p] = cohesion(correlacion(r), grupos)
        res["matriz"][p] = matriz_categorias(r, grupos, orden)
        res["anillo"][p] = evaluar_anillo(res["matriz"][p])
    res["final"] = {c: veredicto_final([res["cohesion"][p][c]["veredicto"] for p in SEPARADOS])
                    for c in orden}
    res["cruzado"] = cruzado(res["matriz"])
    res["vecinos"] = vecinos(estado, rend, grupos)
    return res, rend


def num(x, dec=2):
    return "—" if x is None or pd.isna(x) else f"{x:.{dec}f}".replace(".", ",")


def tabla(cabecera, filas):
    lineas = ["| " + " | ".join(cabecera) + " |", "|" + "---|" * len(cabecera)]
    return "\n".join(lineas + ["| " + " | ".join(str(c) for c in f) + " |" for f in filas])


def informe(res, hoy, demo=False):
    s = [f"# Prueba de las 12 categorías — {hoy:%d/%m/%Y}"]
    if demo:
        s.append("**DATOS SIMULADOS: no sirven para decidir nada.**")
    anillo_ok = all(res["anillo"][p]["pasa"] for p in SEPARADOS) and not res["ausentes"]
    cuenta = pd.Series(res["final"]).value_counts()
    s.append(f"**Orden del anillo: {'PASA' if anillo_ok else 'NO PASA'}.** Categorías: "
             + ", ".join(f"{n} {v}" for v, n in cuenta.items()) + ".")
    if res["ausentes"]:
        s.append("Sin instrumentos aptos (anillo incompleto): " + ", ".join(res["ausentes"]))

    s.append("## 1. ¿Cada categoría es coherente?")
    s.append(f"Dentro = correlación media entre sus instrumentos. Rival = categoría ajena más "
             f"parecida. PASA exige superarla en {num(MARGEN_COHESION)} en los dos periodos.")
    filas = []
    for c in res["orden"]:
        celdas = [c, res["cohesion"]["Total"][c]["n"]]
        for p in SEPARADOS:
            d = res["cohesion"][p][c]
            celdas.append(f"{num(d['dentro'])} / {num(d['fuera'])} {d['rival']}")
        filas.append(celdas + [f"**{res['final'][c]}**"])
    s.append(tabla(["Categoría", "N", *[f"{p}: dentro / rival" for p in SEPARADOS], "Resultado"], filas))

    mal = {p: {a["ticker"]: a for a in res["activos"][p] if a["margen"] < 0} for p in SEPARADOS}
    ambos = sorted(set(mal[SEPARADOS[0]]) & set(mal[SEPARADOS[1]]))
    s.append("### Instrumentos que encajan mejor en otra categoría en los dos periodos")
    s.append(tabla(["Ticker", "Está en", *[f"{p}: encaja en (propia → ajena)" for p in SEPARADOS]], [
        [t, mal[SEPARADOS[0]][t]["categoria"],
         *[f"{mal[p][t]['alternativa']} ({num(mal[p][t]['propia'])} → {num(mal[p][t]['ajena'])})"
           for p in SEPARADOS]] for t in ambos]) if ambos else "Ninguno.")

    s.append("## 2. ¿El orden del anillo es bueno?")
    s.append(f"Puntuación = correlación media entre vecinos. Exige percentil ≥ {PERCENTIL_ANILLO:.0f} "
             f"frente a órdenes al azar y capturar ≥ {GANANCIA_ANILLO:.0%} de la mejora máxima posible.")
    s.append(tabla(["Periodo", "Tu orden", "Azar", "Óptimo", "Percentil", "Mejora capturada", "¿Pasa?"], [
        [p, num(a["propuesto"]), num(a["azar"]), num(a["optimo"]), num(a["percentil"], 1),
         "—" if pd.isna(a["ganancia"]) else f"{a['ganancia']:.0%}", "Sí" if a["pasa"] else "No"]
        for p, a in res["anillo"].items()]))
    for p, a in res["anillo"].items():
        s.append(f"- Óptimo {p}: " + " → ".join(a["orden_optimo"]))

    s.append("## 3. ¿Lo óptimo de un periodo sirve en el otro?")
    s.append("Si tu orden fijo iguala o supera al óptimo del otro periodo, la lógica económica "
             "aguanta mejor que ajustar a datos pasados.")
    s.append(tabla(["Óptimo calculado en", "Evaluado en", "Ese óptimo", "Tu orden fijo"], [
        [x["origen"], x["destino"], num(x["optimo_ajeno"]), num(x["propuesto"])] for x in res["cruzado"]]))

    s.append("## 4. Uniones entre vecinos")
    o = res["orden"]
    filas = []
    for i, c in enumerate(o):
        d = o[(i + 1) % len(o)]
        v = [res["matriz"][p].loc[c, d] for p in SEPARADOS]
        aviso = "cambia de signo" if v[0] * v[1] < 0 else "débil" if min(v) < 0.2 else ""
        filas.append([f"{c} — {d}", *[num(x) for x in v], aviso])
    s.append(tabla(["Unión", *SEPARADOS, "Aviso"], filas))

    s.append("## 5. Universo")
    e = res["estado"]
    s.append(tabla(["Estado", "Instrumentos"], [[k, v] for k, v in e["estado"].value_counts().items()]))
    s.append(tabla(["Categoría", "Entran en la prueba"],
                   [[c, ", ".join(res["grupos"][c])] for c in o]))
    if res["vecinos"]:
        s.append("### En observación y solo precio: categoría más cercana (no cuentan en la prueba)")
        s.append(tabla(["Ticker", "Grupo", "Más cercana", "Correlación"], [
            [v["ticker"], v["categoria"], v["cercana"], num(v["r"])]
            for v in sorted(res["vecinos"], key=lambda v: -v["r"])]))
    return "\n\n".join(s) + "\n"


def datos_demo(universo, hoy, semilla=11):
    """Datos inventados para comprobar que el programa funciona."""
    rng = np.random.default_rng(semilla)
    dias = pd.date_range(INICIO_DESCARGA, hoy - pd.Timedelta(days=1), freq="D")
    n, k = len(dias), len(ANILLO)
    base = rng.normal(0, 0.006, (n, k))
    factor = (base + 0.6 * np.roll(base, 1, 1) + 0.6 * np.roll(base, -1, 1)) / 1.3
    salida = {}
    for f in universo.itertuples():
        j = ANILLO.index(f.categoria) if f.categoria in ANILLO else rng.integers(k)
        r = factor[:, j] + rng.normal(0, 0.005, n)
        if f.ticker in ("BIL", "SGOV", "SHV", "USFR"):
            r = rng.normal(0.0001, 0.0002, n)
        if f.invertir:
            r = -r
        c = 100 * np.exp(np.cumsum(r))
        v = rng.lognormal(0, 0.3, n) * (5e8 if f.ticker.endswith("-USD") else 10 ** rng.uniform(4.5, 7))
        df = pd.DataFrame({"Close": c, "Volume": v}, index=dias)
        salida[f.ticker] = df if f.ticker.endswith("-USD") else df[df.index.day_of_week < 5]
    return salida


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    demo = "--demo" in argv
    hoy = pd.Timestamp(datetime.now(timezone.utc).date())
    universo = cargar_universo(AQUI / "universo.csv")
    if demo:
        precios = datos_demo(universo, hoy)
    else:
        precios = descargar(list(universo["ticker"]))
        faltan = sorted(set(universo["ticker"]) - set(precios))
        if faltan:
            print("Sin datos: " + ", ".join(faltan), file=sys.stderr)
        if len(precios) < COBERTURA_DESCARGA * len(universo):
            raise SystemExit(f"Solo llegaron {len(precios)} de {len(universo)} instrumentos. "
                             "No se publica un resultado parcial; reintenta más tarde.")
    res, rend = analizar(universo, precios, hoy)
    texto = informe(res, hoy, demo)
    salida = AQUI / "salida"
    salida.mkdir(exist_ok=True)
    (salida / "informe.md").write_text(texto, encoding="utf-8")
    res["estado"].to_csv(salida / "instrumentos.csv", quoting=csv.QUOTE_MINIMAL)
    pd.concat(res["matriz"], names=["periodo", "categoria"]).to_csv(salida / "correlaciones_categorias.csv")
    rend.to_csv(salida / "rentabilidades_semanales.csv")
    resumen = os.environ.get("GITHUB_STEP_SUMMARY")
    if resumen:
        with open(resumen, "a", encoding="utf-8") as f:
            f.write(texto)
    print(texto)


if __name__ == "__main__":
    main()
