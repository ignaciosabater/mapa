# Prueba de las 12 categorías

## Cómo ejecutarla (gratis, en GitHub)

1. Crea un repositorio público (o usa el del mapa).
2. Sube `validar_mapa.py`, `pruebas_validar.py`, `universo.csv` y `requirements.txt` a la raíz.
3. El flujo debe quedar en `.github/workflows/validar.yml`. En la web: **Add file → Create new file**,
   escribe esa ruta como nombre y pega el contenido.
4. **Actions → Validar mapa → Run workflow**.
5. Abre la ejecución: el informe aparece en **Summary**. Los CSV están en el artefacto `validacion`.

## Criterios (fijados antes de ver datos)

| Qué | Regla |
|---|---|
| Liquidez mínima | ETF 5 M USD/día; cripto 100 M USD/día (mediana de 63 sesiones) |
| Historia | 80 % de las semanas desde 2022 |
| Duplicado | correlación semanal ≥ 0,97 en la misma categoría: queda el más líquido |
| Solo precio | las divisas al contado cuentan en la prueba (nunca lideran un círculo); los índices locales son referencia |
| Efectivo | volatilidad anual < 2 %: fuera de las correlaciones |
| Categoría coherente | supera a la rival en 0,05, en 2022 y en 2023-hoy |
| Orden del anillo | percentil ≥ 95 y ≥ 70 % de la mejora posible, en ambos periodos |

Son decisiones de diseño, no estándares. No los cambies después de ver el resultado.

## Fuera del universo, a propósito

- Acciones sueltas: representan empresas, no mercados.
- ETF apalancados e inversos: distorsionan el volumen.
- Futuros: duplican los ETF y saltan al cambiar de vencimiento.
- Series de FRED (tipos, diferenciales): siguen como motores, no van en el anillo.

## Límites

- La lista de candidatos es mía y se puede ampliar en `universo.csv`.
- La liquidez se mide hoy y se aplica a la historia; los fondos desaparecidos no están (sesgo de supervivencia).
- Yahoo Finance no es una fuente oficial y puede limitar las descargas.
- Los índices locales cotizan en su moneda y a otra hora: por eso solo son referencia.
