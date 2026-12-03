# Optimizador Cuantitativo de Carteras

Aplicación en Python para construir y analizar carteras de inversión.

- **Estimación:** retorno esperado con CAPM y volatilidad con GARCH(1,1) para cada activo.
- **Optimización:** frontera eficiente de Markowitz con programación no lineal (SLSQP), en tres perfiles (Conservadora, Balanceada, Agresiva) y con límites de concentración por activo (por defecto, entre 2% y 35%).
- **Riesgo:** simulación de Monte Carlo (10.000 escenarios, movimiento browniano geométrico correlacionado mediante descomposición de Cholesky) para estimar VaR y CVaR.

> Proyecto educativo. No constituye asesoramiento financiero.

## Estructura

```
app.py              Interfaz de la aplicación
core/optimizer.py   Motor: estimación, optimización y simulación
backtest.py         Validación out-of-sample y walk-forward
diagnostico.py      Desglose por activo de volatilidad y retorno esperado
```

## Validación del modelo y corrección de una falla

Este proyecto se había dado por terminado, pero faltaba responder una pregunta: **¿qué tan bien predice el modelo lo que pasa después?** Para responderla se agregó un backtest. Este apartado documenta qué se hizo, qué falla apareció y cómo se corrigió.

### Metodología

1. Se estima todo el modelo (CAPM, GARCH, covarianzas y pesos óptimos) **solo con datos anteriores a una fecha de corte**.
2. Se mide cómo le fue a esas carteras en el período posterior, que el modelo no vio: retorno, volatilidad, Sharpe y drawdown realizados, comparados con una cartera equiponderada y con el S&P 500.
3. Se compara **lo que el modelo predijo contra lo que ocurrió**.
4. Se evalúa el VaR diario del 95% con el **test de Kupiec**: si el VaR es correcto, la pérdida real debería superarlo cerca del 5% de los días. El test (razón de verosimilitud, chi-cuadrado con 1 grado de libertad) indica si la tasa observada de excesos es compatible con ese 5%.
5. Se repite con **tres fechas de corte** (2021, 2023 y 2024) y con un **walk-forward** que re-optimiza cada trimestre con una ventana móvil de 3 años.

Universo: 7 ETFs (SPY, EEM, GLD, XLV, XLF, XLE, QQQ), con 10 años de datos de Yahoo Finance.

Quedaron **fuera del backtest** la renta fija cargada manualmente y el ajuste por riesgo país, porque dependen de valores actuales y usarlos para "predecir" el pasado sería mirar el futuro.

### La falla detectada

Antes de corregir, el modelo proyectaba una volatilidad de hasta **4,8 veces** la real y retornos esperados irreales:

| Cartera | Vol. del modelo | Vol. real | Cociente |
|---|---|---|---|
| Agresiva | 59,6% | 12,5% | 4,8× |
| Balanceada | 37,1% | 11,6% | 3,2× |
| Conservadora | 14,5% | 12,4% | 1,2× |

La cartera Agresiva llegaba a un retorno esperado de 107,7% contra 15,2% realizado.

### Diagnóstico

`diagnostico.py` desglosa la volatilidad y el retorno esperado activo por activo. El problema estaba concentrado en un solo activo, **XLE**:

| | Vol. muestral | Vol. GARCH (modelo) | Persistencia (α+β) | Retorno esperado |
|---|---|---|---|---|
| XLE | 33,8% | 159,5% | ≈ 1,000 | 292% (9,9% sin la corrección de Jensen) |

El motor usa la **varianza incondicional** del GARCH, `ω / (1 − α − β)`. Cuando α + β se acerca a 1, el denominador tiende a cero y la varianza se dispara. El control original (`α + β < 1`) no lo evitaba, porque el valor era menor que 1 por una diferencia mínima.

La falla se propagaba en cadena:

1. La volatilidad de XLE quedaba inflada.
2. La corrección de Jensen (`+0,5·σ²`) inflaba además su retorno esperado.
3. El optimizador, que busca el mayor retorno por unidad de riesgo, le asignaba el máximo permitido (35%).
4. Eso contaminaba el retorno y la volatilidad de toda la cartera.

El resto de los activos mostraba una volatilidad GARCH cercana a la muestral.

### Corrección

En `core/optimizer.py` se agregó un límite de persistencia:

```python
LIMITE_PERSISTENCIA_GARCH = 0.99
# Si alpha + beta >= límite (o omega <= 0), se usa la varianza muestral
# en lugar de omega / (1 - alpha - beta).
```

Se mantiene además el respaldo previo: si el GARCH no converge, también se usa la varianza muestral. El umbral de 0,99 es un criterio práctico: los activos sanos tenían persistencias entre 0,96 y 0,98 y no se ven afectados. No se probó que sea el valor óptimo.

### Resultados después de corregir

**Volatilidad del modelo vs. realizada** (modelo / real):

| Cartera | Corte 2021 | Corte 2023 | Corte 2024 |
|---|---|---|---|
| Agresiva | 17,8% / 14,2% | 18,4% / 13,3% | 17,4% / 13,6% |
| Balanceada | 15,3% / 13,0% | 15,7% / 12,6% | 14,7% / 12,7% |
| Conservadora | 12,7% / 12,3% | 12,9% / 12,3% | 12,0% / 13,2% |

El error de volatilidad queda entre **−9% y +38%** (antes, hasta +380%). El modelo tiende a sobreestimar el riesgo de las carteras con más renta variable y acierta bastante en la conservadora.

**VaR 95% (test de Kupiec):**

| Cartera | Excesos observados (2021 / 2023 / 2024) | p-valor (2021 / 2023 / 2024) |
|---|---|---|
| Conservadora | 4,3% / 4,1% / 5,9% | 0,181 / 0,183 / 0,267 |
| Agresiva y Balanceada | entre 1,3% y 3,3% | ≤ 0,026 (se rechaza) |

La Conservadora **aprueba en los tres cortes** (esperado: 5%). La Agresiva y la Balanceada rechazan el test, pero por el lado conservador: tienen menos excesos de los esperados, es decir, el VaR es más ancho de lo necesario.

**Sharpe realizado:**

| | Corte 2021 | Corte 2023 | Corte 2024 |
|---|---|---|---|
| Agresiva | 0,73 | 1,07 | 0,92 |
| Balanceada | 0,71 | 1,10 | 0,98 |
| Conservadora | 0,39 | 0,76 | 0,84 |
| Equiponderada | 0,61 | 0,92 | 0,89 |
| S&P 500 | 0,35 | 0,75 | 0,55 |

**Walk-forward trimestral** (balanceada, 2019-11 a 2026-11, mismas fechas para los tres):

| | Retorno | Volatilidad | Sharpe | Drawdown máx. |
|---|---|---|---|---|
| Walk-forward | 14,5% | 15,8% | 0,60 | −28,1% |
| Equiponderada | 13,8% | 17,4% | 0,50 | −32,9% |
| S&P 500 | 12,0% | 20,1% | 0,34 | −33,9% |

### Limitaciones

- **El retorno esperado del CAPM no es un pronóstico confiable.** La diferencia entre el retorno del modelo y el realizado cambia de signo según el período (de +2,2 a −7,6 puntos). El CAPM toma el retorno promedio del mercado en la ventana de entrenamiento, así que sigue al régimen y no lo anticipa.
- **Los períodos de test se superponen** (el de 2024 está contenido en el de 2023, y este en el de 2021). Los tres cortes no son confirmaciones independientes.
- **La corrección se diseñó después de ver los resultados** del corte original, por lo que no está validada de forma totalmente independiente.
- **Universo acotado:** 7 ETFs, y las carteras Agresiva y Balanceada llevan entre 18% y 35% en QQQ, de lo mejor del período.
- **Sin costos de transacción ni impuestos.**
- **La ventaja de Sharpe sobre la equiponderada es modesta** y proviene de una sola trayectoria histórica. Los límites por activo (2% a 35%) también actúan como regularización y pueden explicar parte del resultado.
- **Sobreestimación de volatilidad** en las carteras Agresiva y Balanceada (+16% a +38%). Una hipótesis es un efecto de régimen: la varianza de largo plazo promedia una ventana de 10 años que incluye 2020 y 2022. No está verificada. El error por activo es mixto: se sobreestiman algunos sectores y se subestima el oro.
- **Renta fija manual y riesgo país:** quedaron sin validar.

### Próximos pasos

- Probar alternativas a la varianza incondicional (pronóstico de varianza del GARCH a un horizonte dado, EWMA de la volatilidad reciente), con un criterio de selección fijado de antemano y evaluadas en cortes y activos no usados para diseñar la corrección.
- Incorporar costos de transacción.
- Probar carteras que no dependan de pronosticar retornos (mínima varianza, paridad de riesgo).
- Ampliar el universo y usar períodos de test independientes.

## Cómo reproducir

Requisitos: `numpy`, `pandas`, `scipy`, `arch`, `yfinance`.

```
python backtest.py      # backtest, Kupiec y walk-forward
python diagnostico.py   # desglose por activo
```

En ambos archivos, los tickers y la fecha de corte se ajustan al final (`TICKERS` y `FECHA_CORTE`). Se requiere conexión a internet para descargar precios.
