# Quant Risk Engine — Optimizador de Carteras

Aplicación de escritorio en Python para construir y analizar carteras de
inversión combinando **CAPM**, **GARCH(1,1)** y **simulación de Monte Carlo**
para estimar retorno esperado, riesgo y métricas de cola (VaR/CVaR), con
optimización vía **SLSQP** (frontera eficiente de Markowitz).

> ⚠️ **Disclaimer**: este es un proyecto educativo desarrollado como parte de
> una formación en Ciencias Actuariales. No constituye asesoramiento
> financiero ni una recomendación de inversión. Ver la sección
> [Limitaciones y supuestos](#limitaciones-y-supuestos-conocidos) antes de
> usarlo con capital real.

---

## Índice

- [¿Qué hace esta herramienta?](#qué-hace-esta-herramienta)
- [Características principales](#características-principales)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Instalación](#instalación)
- [Uso rápido](#uso-rápido)
- [Metodología (resumen)](#metodología-resumen)
- [Renta fija manual y Modo Estrés](#renta-fija-manual-y-modo-estrés)
- [Limitaciones y supuestos conocidos](#limitaciones-y-supuestos-conocidos)
- [Posibles mejoras](#posibles-mejoras)
- [Licencia](#licencia)

---

## ¿Qué hace esta herramienta?

A partir de una lista de tickers, un capital y un horizonte de inversión, la
app:

1. Descarga precios históricos (Yahoo Finance) y los convierte en
   retornos logarítmicos.
2. Estima el **retorno esperado** de cada activo con CAPM y su
   **volatilidad** con un modelo **GARCH(1,1)** de innovaciones t-Student.
3. Arma la **matriz de covarianzas** de la cartera, incluyendo instrumentos
   de renta fija sin precio de mercado descargable (bonos, FCIs) mediante
   parámetros configurables por el usuario.
4. Optimiza la asignación de capital con `scipy.optimize` (SLSQP), en tres
   modos distintos (ver abajo).
5. Corre una **simulación de Monte Carlo** (Movimiento Browniano Geométrico
   correlacionado vía descomposición de Cholesky) para estimar VaR y CVaR al
   horizonte elegido.
6. Muestra un informe completo (Sharpe, Sortino, Max Drawdown, Beta,
   descomposición de riesgo por activo) y permite exportarlo a Excel + PNG.

## Características principales

- **Tres modos de análisis:**
  - **A — Carteras Base**: genera automáticamente tres carteras (Conservadora,
    Balanceada, Agresiva) sobre la frontera eficiente.
  - **B — Pesos Manuales**: el usuario define los pesos y la app calcula
    todas las métricas de riesgo sobre esa cartera.
  - **C — Retorno Objetivo**: encuentra la cartera de mínima varianza que
    alcanza un retorno esperado dado, dentro de una tolerancia.
- **Ajuste por riesgo país** para tickers argentinos (ADRs y acciones
  locales).
- **Conversión automática a USD** de tickers denominados en pesos (sufijo
  `.BA`), usando el tipo de cambio USD/ARS para no mezclar riesgo cambiario
  con riesgo accionario.
- **Renta fija manual configurable**: instrumentos sin precio descargable
  (bonos, FCIs) con retorno esperado y volatilidad editables desde la
  interfaz, en vez de valores fijos en el código.
- **Modo Estrés**: recalcula el riesgo de la cartera asumiendo una
  volatilidad y correlaciones más altas para la renta fija manual, para ver
  cuánto cambia el perfil de riesgo si ese supuesto resulta optimista.
- **Límites de concentración** (por número de activos) y límites manuales
  por ticker, para evitar carteras degeneradas concentradas en 1-2 activos.
- **Exportación** a `.xlsx` (3 hojas: visión macro, descomposición por
  activo, matriz de correlación) y `.png` (gráfico de asignación + panel de
  KPIs).

## Estructura del proyecto

```
QuantOptimizer/
├── app.py                     # Interfaz gráfica (CustomTkinter)
├── core/
│   ├── __init__.py
│   └── optimizer.py           # Motor cuantitativo: CAPM, GARCH, optimización, Monte Carlo
├── requirements.txt           # Dependencias del proyecto
└── Reportes_cuantitativos/    # Se crea automáticamente al exportar un informe
```

- **`app.py`**: capa de presentación. No contiene lógica financiera —
  recolecta inputs del usuario, valida el formulario, dispara el análisis en
  un hilo secundario (para no congelar la ventana) y renderiza los
  resultados (texto, gráfico de torta, diálogo de configuración de renta
  fija).
- **`core/optimizer.py`**: toda la lógica cuantitativa. Se puede usar de
  forma independiente de la interfaz (por ejemplo, desde un notebook o un
  script) importando `core.optimizer`.

## Instalación

**Requisitos:** Python 3.10+ recomendado.

1. Cloná el repositorio:

   ```bash
   git clone https://github.com/<tu-usuario>/<tu-repo>.git
   cd <tu-repo>
   ```

2. (Recomendado) Creá un entorno virtual:

   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. Instalá las dependencias:

   ```bash
   pip install -r requirements.txt
   ```

   > En Linux, si falla la importación de `tkinter`, instalá el paquete de
   > sistema correspondiente antes de este paso:
   > `sudo apt install python3-tk`

4. Ejecutá la aplicación (desde la raíz del proyecto, no desde `core/`):

   ```bash
   python app.py
   ```

### Dependencias (`requirements.txt`)

```
customtkinter
numpy
pandas
scipy
matplotlib
yfinance
arch
openpyxl
```

## Uso rápido

1. Ingresá los tickers separados por coma (ej. `SPY, QQQ, GLD`).
2. Definí capital y horizonte de inversión (en años, admite fracciones —
   ej. `0.5`).
3. Elegí el modo de análisis (A, B o C) y completá los campos que
   correspondan.
4. Si tu cartera incluye instrumentos de renta fija manual, hacé clic en
   **"⚙ Configurar Renta Fija"** para ajustar sus parámetros o activar el
   Modo Estrés.
5. Presioná **"Iniciar Análisis"**. El resultado aparece en la pestaña
   "Resultados" (métricas + descomposición por activo) y "Gráfico de Pesos"
   (torta de asignación).
6. Exportá el informe con **"Exportar a Excel/PNG"** si lo necesitás.

## Metodología (resumen)

- **Retorno esperado**: CAPM de un factor
  ($E[r_i] = r_f + \beta_i(E[r_m]-r_f)$), estimado sobre 5 años de retornos
  logarítmicos diarios, con corrección de Jensen para convertir el estimador
  logarítmico a un retorno aritmético comparable con la tasa libre de
  riesgo, y una prima adicional de riesgo país para tickers argentinos.
- **Volatilidad**: GARCH(1,1) con innovaciones t-Student, ajustado por
  máxima verosimilitud, usando la varianza incondicional de largo plazo del
  proceso ($\omega/(1-\alpha-\beta)$) como estimador de volatilidad anual.
- **Correlaciones**: históricas (Pearson) entre activos con precio de
  mercado; correlaciones de estrés asumidas para instrumentos sin serie de
  precios propia.
- **Optimización**: SLSQP (`scipy.optimize.minimize`) sobre la matriz de
  covarianzas resultante, con restricción de pesos que suman 1 y bounds de
  concentración.
- **VaR / CVaR**: simulación de Monte Carlo (10.000 escenarios) de
  Movimiento Browniano Geométrico correlacionado vía descomposición de
  Cholesky, al horizonte de inversión elegido.

*(Para una explicación línea por línea de cada fórmula y su justificación,
ver la guía de estudio incluida en el repo / conversación de desarrollo.)*

## Renta fija manual y Modo Estrés

Los instrumentos sin precio descargable (bonos OTC, FCIs) se definen en
`core/optimizer.py` dentro del diccionario `RENTA_FIJA_MANUAL`:

```python
RENTA_FIJA_MANUAL = {
    'YM42O': {'E_R': 0.085, 'Vol': 0.02},
    'MGC3O': {'E_R': 0.075, 'Vol': 0.02},
    'BPY26': {'E_R': 0.120, 'Vol': 0.04},
    'FCI-LATAM': {'E_R': 0.060, 'Vol': 0.03}
}
```

Para agregar un instrumento nuevo, sumá una entrada a este diccionario con
su retorno esperado (`E_R`) y volatilidad (`Vol`) anuales, como fracción
decimal. Estos valores se pueden **sobrescribir por sesión** desde el botón
"⚙ Configurar Renta Fija" de la interfaz, sin tocar el código.

El **Modo Estrés**, disponible en el mismo panel, multiplica la volatilidad
asumida de estos instrumentos por un factor configurable (default 4x) y
sube las correlaciones bono-acción / bono-bono hacia valores de crisis —
útil para ver qué tan sensible es la cartera al supuesto de "bajo riesgo"
de la renta fija manual, dado que ese supuesto no está validado contra
ninguna serie histórica real.

## Limitaciones y supuestos conocidos

Este modelo simplifica bastante la realidad. Antes de usarlo para decisiones
reales, tené en cuenta:

- **CAPM de un solo factor**: no captura primas de tamaño, valor, momentum
  ni otros factores conocidos en la literatura (Fama-French y sucesores).
- **Riesgo de estimación**: el retorno esperado es, por lejos, el input más
  ruidoso del modelo. La optimización de Markowitz sin ajustes es sensible a
  ese ruido ("error-maximization" de Michaud); los bounds de concentración
  mitigan esto parcialmente, pero no lo eliminan.
- **Renta fija manual sin backtesting real**: el Max Drawdown y el Sortino
  históricos de estos instrumentos se calculan con un retorno diario
  constante (no hay serie de precios real), por lo que **subestiman** su
  riesgo histórico real. El modelo avisa esto explícitamente en el reporte
  cuando aplica.
- **Correlaciones de estrés fijas**: los supuestos de correlación para
  instrumentos sin precio de mercado son juicio de experto, no estimaciones
  empíricas — revisalos periódicamente.
- **Sin costos de transacción, slippage ni impuestos**: el retorno neto real
  de implementar cualquiera de estas carteras será menor al mostrado.
- **Sin backtesting out-of-sample**: no hay validación de que estas
  carteras se hubieran comportado bien en períodos fuera de la ventana usada
  para estimarlas.

## Posibles mejoras

- Shrinkage del vector de retornos esperados (James-Stein, Black-Litterman).
- Frontera eficiente resampleada (Michaud) en vez de un único punto óptimo.
- Serie de precios real (ej. valor de cuota diario vía CAFCI) para los
  instrumentos de renta fija manual, en vez de un proxy constante.
- Backtesting walk-forward de las carteras generadas.
- Costos de transacción y rebalanceo en el cálculo de retorno neto.

## Licencia

_Agregá acá la licencia que prefieras para el repositorio (ej. MIT) o
quitá esta sección si el proyecto es de uso personal/privado._
