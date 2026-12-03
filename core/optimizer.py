import numpy as np
import pandas as pd
import yfinance as yf
import scipy.stats as stats
from scipy.stats import skew, kurtosis
from scipy.optimize import minimize
from arch import arch_model
import itertools
import warnings
import os
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ==========================================
# CONSTANTES INSTITUCIONALES Y OVERRIDES
# ==========================================

# 1. Renta Fija (TIR Esperada y Volatilidad Baja)
#    E_R se asume como retorno ARITMÉTICO esperado (TIR/yield), consistente con rf_rate.
RENTA_FIJA_MANUAL = {
    'YM42O': {'E_R': 0.085, 'Vol': 0.02},
    'MGC3O': {'E_R': 0.075, 'Vol': 0.02},
    'BPY26': {'E_R': 0.120, 'Vol': 0.04},
    'FCI-LATAM': {'E_R': 0.060, 'Vol': 0.03}
}

# 2. Ajuste por Riesgo País (EMBI)
TICKERS_ARGENTINOS = ['GGAL', 'PAM', 'YPF', 'CEPU', 'TGS', 'VIST', 'TRAN.BA', 'PAMP.BA', 'DGCU2.BA']
RIESGO_PAIS = 0.14  # 14% de prima de riesgo país actual (ajustable)

# 3. Correlaciones de estrés: se usan SOLO cuando no existe una serie de precios real
#    para estimar la correlación empíricamente (bonos manuales sin cotización descargable).
CORRELACION_ESTRES_RF_EQUITY = 0.35  # Bono manual  <->  Acción/ETF con precio de mercado
CORRELACION_ESTRES_RF_RF = 0.75      # Bono manual  <->  Bono manual (mismo riesgo país/crédito)

# 4. Ventana histórica: rolling window relativo a hoy, NO una fecha de calendario fija.
#    Con una fecha fija, la ventana de estimación crece cada año que pasa y desplaza
#    silenciosamente el régimen estadístico (mezcla más y más historia vieja con el tiempo).
LOOKBACK_YEARS = 5
# Límite de persistencia del GARCH (alpha + beta). Por encima, la varianza incondicional
# omega/(1-alpha-beta) se vuelve inestable y se usa la varianza muestral.
LIMITE_PERSISTENCIA_GARCH = 0.99

# 5. Tickers denominados en pesos argentinos (BYMA) que requieren conversión a USD antes
#    de estimar CAPM/GARCH/correlaciones junto a activos dolarizados (SPY, ADRs).
SUFIJO_PESOS = '.BA'
FX_TICKER = 'ARS=X'  # USD/ARS spot (cotizado como ARS por USD) vía yfinance


def obtener_datos(tickers):
    tickers_rv = [t for t in tickers if t not in RENTA_FIJA_MANUAL]

    if not tickers_rv:
        retornos_mercado = pd.Series(dtype=float, name='^GSPC')
        retornos_activos = pd.DataFrame(columns=tickers_rv)
        return retornos_activos, retornos_mercado, tickers_rv

    tickers_ba = [t for t in tickers_rv if t.endswith(SUFIJO_PESOS)]
    tickers_descarga = tickers_rv + ['^GSPC']
    if tickers_ba:
        tickers_descarga = tickers_descarga + [FX_TICKER]

    start_date = (datetime.now() - timedelta(days=365 * LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")
    raw_data = yf.download(tickers_descarga, start=start_date, end=end_date, progress=False)

    if raw_data.empty:
        raise ValueError("No se pudieron descargar los datos. Verifica los tickers ingresados.")

    if isinstance(raw_data.columns, pd.MultiIndex):
        if 'Adj Close' in raw_data.columns.levels[0]:
            data = raw_data['Adj Close']
        elif 'Close' in raw_data.columns.levels[0]:
            data = raw_data['Close']
        else:
            raise KeyError("No se encontró ni 'Adj Close' ni 'Close' en el DataFrame.")
    else:
        if 'Adj Close' in raw_data.columns:
            data = raw_data['Adj Close']
        elif 'Close' in raw_data.columns:
            data = raw_data['Close']
        else:
            raise KeyError("No se encontró ni 'Adj Close' ni 'Close' en el DataFrame.")

    log_returns = np.log(data / data.shift(1)).dropna()

    for t in tickers_descarga:
        if t not in log_returns.columns:
            raise ValueError(f"No se encontraron datos para el ticker {t}")

    # --- Conversión a USD de los tickers denominados en pesos (BYMA, sufijo .BA) ---
    # Para retornos LOGARÍTMICOS, la conversión de moneda es EXACTA (no una aproximación):
    #   log(V_USD_t / V_USD_t-1) = log(V_ARS_t / V_ARS_t-1) - log(FX_t / FX_t-1)
    # con FX cotizado como ARS por USD. Sin este ajuste, el riesgo de devaluación del
    # peso queda mezclado indistinguiblemente con el riesgo accionario del papel, y su
    # correlación/covarianza contra activos dolarizados (SPY, ADRs) queda distorsionada
    # (normalmente inflada, porque ambos "suben" en pesos cuando el peso se devalúa).
    if tickers_ba:
        fx_log_return = log_returns[FX_TICKER]
        for t in tickers_ba:
            log_returns[t] = log_returns[t] - fx_log_return
        log_returns = log_returns.drop(columns=[FX_TICKER])

    retornos_activos = log_returns[tickers_rv]
    retornos_mercado = log_returns['^GSPC']

    return retornos_activos, retornos_mercado, tickers_rv


def calcular_modelos_predictivos(retornos_activos, retornos_mercado, tickers, tickers_rv, rf_rate=0.051,
                                  rf_overrides=None, modo_estres=False,
                                  stress_vol_mult=4.0, stress_corr_rf_equity=0.70, stress_corr_rf_rf=0.92,
                                  callback=None):
    """
    rf_overrides: dict opcional {ticker: {'E_R': valor, 'Vol': valor}} para pisar, instrumento
        por instrumento, los valores por defecto de RENTA_FIJA_MANUAL. Permite al usuario
        controlar explícitamente el riesgo que el modelo le asume a cada bono/FCI manual,
        en vez de depender de una constante hardcodeada en el código.

    modo_estres: si True, escala la volatilidad de TODOS los instrumentos de renta fija
        manual por 'stress_vol_mult' y reemplaza las correlaciones de estrés base
        (CORRELACION_ESTRES_RF_EQUITY / CORRELACION_ESTRES_RF_RF) por las versiones de
        crisis (stress_corr_rf_equity / stress_corr_rf_rf). Deliberadamente NO toca el
        E[R] de estos instrumentos: el objetivo es aislar "¿cuánto más riesgo real tiene
        esto?" de "¿cuánto rinde?", para no mezclar ambos efectos en el mismo botón.
    """
    if callback: callback("[+] 2/4 Modelando Esperanza Matemática (CAPM Ajustado + TIR)...")

    rf_overrides = rf_overrides or {}

    n = len(tickers)
    vector_er = np.zeros(n)
    volatilidades = np.zeros(n)
    matriz_correlacion = np.eye(n)  # Matriz Identidad base

    if tickers_rv:
        er_mercado_log = retornos_mercado.mean() * 252
        var_mercado = retornos_mercado.var() * 252
        returns_100 = retornos_activos * 100
        corr_historica_rv = retornos_activos.corr().values

    if callback: callback("[+] 3/4 Construyendo Matriz de Covarianzas con Estrés de Liquidez...")

    for i, ticker in enumerate(tickers):
        if ticker in RENTA_FIJA_MANUAL:
            # Base: valor por defecto, salvo que el usuario lo haya pisado explícitamente
            params = dict(RENTA_FIJA_MANUAL[ticker])
            if ticker in rf_overrides:
                params.update(rf_overrides[ticker])

            vector_er[i] = params['E_R']
            vol_base = params['Vol']

            if modo_estres:
                # El multiplicador se aplica sobre la vol ya ajustada por el usuario (su
                # "caso base"), no sobre el default hardcodeado: el estrés pregunta
                # "¿y si MI supuesto resulta demasiado optimista?", no reemplaza el supuesto.
                vol_base = vol_base * stress_vol_mult

            volatilidades[i] = vol_base

        else:
            # --- CAPM estimado sobre retornos logarítmicos ---
            cov_activo_mercado = retornos_activos[ticker].cov(retornos_mercado) * 252
            beta = cov_activo_mercado / var_mercado
            er_capm_log = rf_rate + beta * (er_mercado_log - rf_rate)

            # Ajuste por Riesgo País a activos emergentes
            if ticker in TICKERS_ARGENTINOS:
                er_capm_log += RIESGO_PAIS

            # Varianza GARCH(1,1)-t
            mod = arch_model(returns_100[ticker], mean='Constant', vol='Garch', p=1, q=1, dist='t')
            res = mod.fit(disp='off')

            if getattr(res, 'convergence_flag', 0) != 0:
                # El optimizador de máxima verosimilitud del GARCH no convergió: no hay
                # que confiar en omega/alpha/beta, se cae a la varianza muestral simple
                # como fallback conservador (mismo criterio que ya usaba el código para
                # el caso de no-estacionariedad alpha+beta>=1).
                var_incondicional = returns_100[ticker].var()
            else:
                omega = res.params.get('omega', 0)
                alpha = res.params.get('alpha[1]', 0)
                beta_g = res.params.get('beta[1]', 0)

                if (alpha + beta_g) < LIMITE_PERSISTENCIA_GARCH and omega > 0:
                    var_incondicional = omega / (1 - alpha - beta_g)
                else:
                    var_incondicional = returns_100[ticker].var()

            vol_anual = (np.sqrt(var_incondicional) / 100) * np.sqrt(252)
            volatilidades[i] = vol_anual

            # --- Corrección de Jensen: retorno esperado LOGARÍTMICO -> ARITMÉTICO ---
            # Si X = log(1+R) ~ N(mu_log, var_log), entonces E[R] = exp(mu_log + 0.5*var_log) - 1.
            # er_capm_log ya es un estimado de mu_log (media de log-retornos vía CAPM).
            # Sin esta corrección, el retorno esperado queda sistemáticamente SUBESTIMADO,
            # tanto más cuanto mayor es la volatilidad del activo (penaliza más a lo más
            # riesgoso), y además queda en una escala distinta a rf_rate (que es una tasa
            # simple/aritmética, no logarítmica) — comparar ambas directamente sesga el
            # CAPM y, más adelante, cualquier cálculo que combine vector_er con rf_rate.
            var_log_anual = vol_anual ** 2
            er_capm_arit = np.exp(er_capm_log + 0.5 * var_log_anual) - 1
            vector_er[i] = er_capm_arit

    # --- Matriz de correlación ---
    # En Modo Estrés, las correlaciones bono-acción y bono-bono suben hacia sus versiones
    # de crisis (por defecto 0.70 y 0.92): en un evento de crédito/soberano real, la
    # renta fija manual tiende a moverse mucho más en línea con el mercado y entre sí de
    # lo que sugiere una correlación "normal".
    corr_rf_equity_activa = stress_corr_rf_equity if modo_estres else CORRELACION_ESTRES_RF_EQUITY
    corr_rf_rf_activa = stress_corr_rf_rf if modo_estres else CORRELACION_ESTRES_RF_RF

    for idx_i, t_i in enumerate(tickers):
        for idx_j, t_j in enumerate(tickers):
            if idx_i == idx_j:
                matriz_correlacion[idx_i, idx_j] = 1.0
            elif t_i in tickers_rv and t_j in tickers_rv:
                # Ambos con precio de mercado: usamos la correlación histórica real
                idx_rv_i = tickers_rv.index(t_i)
                idx_rv_j = tickers_rv.index(t_j)
                matriz_correlacion[idx_i, idx_j] = corr_historica_rv[idx_rv_i, idx_rv_j]
            elif t_i not in tickers_rv and t_j not in tickers_rv:
                # SOLUCIÓN: dos bonos manuales SIN serie de precios propia caían antes en
                # el mismo "else" genérico que la correlación bono-acción (0.35), pese a
                # que ambos suelen compartir el mismo factor de riesgo país/crédito y por
                # lo tanto una correlación mucho más alta entre sí. Usar 0.35 ahí inflaba
                # artificialmente el beneficio de diversificación dentro del tramo de
                # renta fija.
                matriz_correlacion[idx_i, idx_j] = corr_rf_rf_activa
            else:
                # Bono manual vs. acción/ETF: estrés de liquidez asumido
                matriz_correlacion[idx_i, idx_j] = corr_rf_equity_activa

    matriz_diagonal_vol = np.diag(volatilidades)
    cov_matrix_predictiva = np.dot(matriz_diagonal_vol, np.dot(matriz_correlacion, matriz_diagonal_vol))

    return vector_er, cov_matrix_predictiva


def generar_bounds(tickers, limites_usuario, usar_limites_invisibles):
    num_activos = len(tickers)
    if num_activos <= 2:
        max_w, min_w = 1.0, 0.0
    elif num_activos == 3:
        max_w, min_w = 0.60, 0.01
    else:
        max_w, min_w = 0.35, 0.02

    bounds = []
    for ticker in tickers:
        lb = min_w if usar_limites_invisibles else 0.0
        ub = max_w if usar_limites_invisibles else 1.0
        if limites_usuario and ticker in limites_usuario:
            ub = min(ub, limites_usuario[ticker])
        bounds.append((lb, ub))
    return tuple(bounds)


def optimizar_cartera(tickers, vector_er, cov_matrix, limites_usuario, usar_limites_invisibles, callback=None):
    if callback: callback("Optimizando Frontera Eficiente (SLSQP)...")
    rf_rate = 0.051
    num_activos = len(tickers)

    bounds = generar_bounds(tickers, limites_usuario, usar_limites_invisibles)
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})

    def port_vol(w):
        var = np.dot(w.T, np.dot(cov_matrix, w))
        return np.sqrt(max(var, 0.0))  # evita sqrt(negativo) por ruido numérico

    def neg_sharpe(w):
        ret = np.sum(w * vector_er)
        vol = port_vol(w)
        if vol < 1e-8:
            return 1e6  # penaliza combinaciones degeneradas (varianza ~0) en vez de dividir por 0
        return -(ret - rf_rate) / vol

    init_guess = np.array(num_activos * [1. / num_activos])

    # 1. Cartera Conservadora (Min Varianza)
    res_min_vol = minimize(port_vol, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    if not res_min_vol.success:
        raise ValueError(f"El optimizador no convergió para la Cartera Conservadora (Min. Varianza): {res_min_vol.message}")
    w_cons = res_min_vol.x

    # 2. Cartera Agresiva (Max Sharpe)
    res_max_sharpe = minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    if not res_max_sharpe.success:
        raise ValueError(f"El optimizador no convergió para la Cartera Agresiva (Max. Sharpe): {res_max_sharpe.message}")
    w_agr = res_max_sharpe.x

    # 3. Cartera Balanceada (Target = Volatilidad intermedia)
    vol_cons = port_vol(w_cons)
    vol_agr = port_vol(w_agr)
    vol_obj = vol_cons + (vol_agr - vol_cons) / 2

    def obj_balanceada(w):
        ret = np.sum(w * vector_er)
        penalty = 1000 * (port_vol(w) - vol_obj) ** 2
        return -ret + penalty

    res_bal = minimize(obj_balanceada, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    if not res_bal.success:
        raise ValueError(f"El optimizador no convergió para la Cartera Balanceada: {res_bal.message}")
    w_bal = res_bal.x

    def create_profile(w):
        w = np.clip(w, 0, None)  # SLSQP puede devolver residuos negativos ínfimos (~1e-9) por tolerancia numérica
        w = np.round(w, 4)
        total = np.sum(w)
        w = w / total if total > 0 else w  # Normalizar flotantes a 1 exacto
        ret = np.sum(w * vector_er)
        vol = port_vol(w)
        sharpe = (ret - rf_rate) / vol if vol > 0 else 0.0
        s = pd.Series([ret, vol, sharpe] + list(w), index=['Retorno', 'Volatilidad', 'Sharpe'] + tickers)
        return s

    perfiles = {
        'Agresiva': create_profile(w_agr),
        'Balanceada': create_profile(w_bal),
        'Conservadora': create_profile(w_cons)
    }

    return perfiles


def optimizar_cartera_objetivo(tickers, vector_er, cov_matrix, target, tol, limites_usuario, usar_limites_invisibles, callback=None):
    if callback: callback(f"Buscando retorno objetivo de {target:.2%}...")

    bounds = generar_bounds(tickers, limites_usuario, usar_limites_invisibles)
    constraints_target = (
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        {'type': 'ineq', 'fun': lambda w: np.sum(w * vector_er) - (target - tol)},
        {'type': 'ineq', 'fun': lambda w: (target + tol) - np.sum(w * vector_er)}
    )

    init_guess = np.array(len(tickers) * [1. / len(tickers)])
    res_target = minimize(lambda w: np.sqrt(max(np.dot(w.T, np.dot(cov_matrix, w)), 0.0)),
                           init_guess, method='SLSQP', bounds=bounds, constraints=constraints_target)

    if not res_target.success:
        raise ValueError(f"Imposible matemáticamente o el optimizador no convergió. El retorno {target:.2%} "
                          f"podría estar fuera de la frontera factible dados tus límites. Detalle: {res_target.message}")

    pesos_optimos = np.clip(res_target.x, 0, None)
    total = np.sum(pesos_optimos)
    if total <= 0:
        raise ValueError("La optimización devolvió una cartera degenerada (pesos nulos). Revisa los límites ingresados.")
    pesos_optimos = pesos_optimos / total

    return pesos_optimos


def calcular_metricas_avanzadas(pesos, vector_er, cov_matrix, retornos_activos, retornos_mercado, tickers, capital,
                                  horizonte_anios=1, rf_rate=0.051, corr_rf_equity_para_beta=CORRELACION_ESTRES_RF_EQUITY):
    # 1. Métricas Anualizadas Base
    port_return = np.sum(pesos * vector_er)
    port_vol = np.sqrt(max(np.dot(pesos.T, np.dot(cov_matrix, pesos)), 0.0))
    sharpe_ratio = (port_return - rf_rate) / port_vol if port_vol > 0 else 0.0

    retornos_simples_activos = np.exp(retornos_activos) - 1

    # Agregar rentas fijas al histórico como retorno diario constante
    tiene_renta_fija = False
    for i, t in enumerate(tickers):
        if t not in retornos_simples_activos.columns and t in RENTA_FIJA_MANUAL:
            # FIX: usar el E[R] EFECTIVO ya resuelto en vector_er (que ya incorpora
            # cualquier override del usuario), no volver a leer el default hardcodeado
            # de RENTA_FIJA_MANUAL. Si no, un usuario que sube el E_R de un bono desde
            # la UI vería ese cambio reflejado en Retorno/Sharpe pero NO en el Max
            # Drawdown/Sortino históricos, que seguirían usando el valor viejo.
            tasa_diaria = vector_er[i] / 252
            retornos_simples_activos[t] = tasa_diaria
            tiene_renta_fija = True

    # Alinear columnas con el orden de pesos
    retornos_simples_activos = retornos_simples_activos[tickers]

    retornos_historicos_cartera = (retornos_simples_activos * pesos).sum(axis=1)

    # 2. PROYECCIÓN A "T" AÑOS: SIMULACIÓN DE MONTE CARLO (GBM correlacionado)
    N_escenarios = 10000
    varianzas = np.diag(cov_matrix)

    # vector_er es un retorno ARITMÉTICO esperado (ver calcular_modelos_predictivos).
    # Para el GBM necesitamos el drift LOGARÍTMICO: mu_log = ln(1+E[R]) - 0.5*var_log.
    # ANTES: se restaba 0.5*var directamente sobre vector_er asumiendo que éste ya era
    # un drift logarítmico. Como vector_er (vía la corrección de Jensen de más arriba)
    # es ahora un retorno aritmético, restar 0.5*var otra vez aquí sin antes pasar por
    # log(1+R) duplicaba la penalización por varianza y sesgaba la simulación -y por lo
    # tanto el VaR/CVaR- de forma artificialmente pesimista, tanto más cuanto más
    # volátil el activo.
    drift = np.log(1 + vector_er) - (0.5 * varianzas)

    # Descomposición de Cholesky de la matriz de covarianzas para generar shocks correlacionados
    try:
        L = np.linalg.cholesky(cov_matrix)
    except np.linalg.LinAlgError:
        # Fallback en caso de que la matriz no sea definida positiva tras forzar la correlación
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        eigenvalues[eigenvalues < 0] = 1e-8
        cov_matrix = np.dot(eigenvectors, np.dot(np.diag(eigenvalues), eigenvectors.T))
        L = np.linalg.cholesky(cov_matrix)

    # Generar variables normales aleatorias (10,000 escenarios)
    shocks_aleatorios = np.random.standard_normal((len(pesos), N_escenarios))
    shocks_correlacionados = np.dot(L, shocks_aleatorios)

    # Calcular retornos terminales simulados para cada activo tras T años
    # Ecuación de Movimiento Browniano: S_T = S_0 * exp(drift*T + vol*sqrt(T)*Z)
    retornos_terminales_activos = np.exp(drift[:, None] * horizonte_anios + np.sqrt(horizonte_anios) * shocks_correlacionados) - 1

    # El retorno terminal del portafolio es la suma ponderada
    retornos_terminales_portafolio = np.dot(pesos, retornos_terminales_activos)

    # 3. VaR y CVaR de Monte Carlo (Percentil 5 de los escenarios finales)
    var_percent_mc = np.percentile(retornos_terminales_portafolio, 5)
    var_dinero_T = capital * abs(var_percent_mc) if var_percent_mc < 0 else 0

    tail_mc = retornos_terminales_portafolio[retornos_terminales_portafolio <= var_percent_mc]
    cvar_percent_mc = tail_mc.mean() if len(tail_mc) > 0 else var_percent_mc
    cvar_dinero_T = capital * abs(cvar_percent_mc) if cvar_percent_mc < 0 else 0

    # 4. Sortino: desviación semi-estándar respecto a la tasa libre de riesgo diaria (MAR),
    #    calculada sobre TODAS las observaciones (no solo los días negativos).
    #    ANTES: se usaba el std() del subconjunto de retornos negativos, que mide la
    #    dispersión alrededor de SU PROPIA media negativa (no respecto al mínimo
    #    aceptable) y descarta del cálculo los días de retorno ~0, subestimando/
    #    distorsionando la downside deviation real.
    mar_diario = rf_rate / 252
    downside_diff = np.minimum(retornos_historicos_cartera - mar_diario, 0.0)
    downside_vol = np.sqrt(np.mean(downside_diff ** 2)) * np.sqrt(252)
    sortino_ratio = (port_return - rf_rate) / downside_vol if downside_vol > 0 else 0.0

    retorno_acumulado = (1 + retornos_historicos_cartera).cumprod()
    pico_historico = retorno_acumulado.cummax()
    drawdowns = (retorno_acumulado - pico_historico) / pico_historico
    max_dd = drawdowns.min()

    betas_individuales = []
    var_mercado_hist = retornos_mercado.var()
    vol_mercado_hist = np.sqrt(var_mercado_hist) * np.sqrt(252)  # anualizada, para comparar contra cov_matrix (ya anualizada)
    for i, t in enumerate(tickers):
        if t in retornos_activos.columns:
            cov_activo_mercado = retornos_activos[t].cov(retornos_mercado)
            beta_activo = cov_activo_mercado / var_mercado_hist
        else:
            # SOLUCIÓN: antes se forzaba beta=0 ("renta fija ortogonal al mercado"), lo
            # cual contradice al propio modelo, que en calcular_modelos_predictivos SÍ le
            # asigna una correlación de estrés (CORRELACION_ESTRES_RF_EQUITY) distinta de
            # cero con el resto de la cartera. Se deriva aquí un beta IMPLÍCITO
            # consistente con esa misma correlación y con la volatilidad ya usada para
            # construir cov_matrix, en lugar de una cifra que subestima la exposición
            # real de la cartera al mercado cuando hay renta fija.
            vol_bono = np.sqrt(cov_matrix[i, i])
            beta_activo = corr_rf_equity_para_beta * vol_bono / vol_mercado_hist if vol_mercado_hist > 0 else 0.0
        betas_individuales.append(beta_activo)

    betas_individuales = np.array(betas_individuales)
    beta_portafolio = np.sum(pesos * betas_individuales)

    cov_weights = np.dot(cov_matrix, pesos)
    mrc = (pesos * cov_weights) / port_vol if port_vol > 0 else np.zeros_like(pesos)
    mrc_porcentaje = mrc / port_vol if port_vol > 0 else np.zeros_like(pesos)

    metricas = {
        'Retorno': port_return, 'Volatilidad': port_vol, 'Sharpe': sharpe_ratio,
        'Sortino': sortino_ratio, 'Max_DD': max_dd, 'Beta_Port': beta_portafolio,
        'VaR': var_dinero_T, 'CVaR': cvar_dinero_T,
        'Betas_Ind': betas_individuales, 'MRC': mrc_porcentaje,
        'Horizonte': horizonte_anios,
        # Advertencia metodológica: el Max DD histórico de la porción de renta fija se
        # calcula con retorno diario CONSTANTE (no hay precio de mercado descargable),
        # por lo que el Max DD total probablemente SUBESTIMA la caída real de la cartera.
        'Caveat_RF_DD': tiene_renta_fija,
    }
    return metricas


def generar_reportes(tickers, pesos_optimos, met, matriz_corr, nombre_radiografia):
    carpeta = "Reportes_cuantitativos"
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_base = f"{carpeta}/Reporte_{timestamp}"

    metricas_nombres = ['Retorno Esperado E[R]', 'Volatilidad', 'Ratio de Sharpe', 'Ratio de Sortino',
                         'Beta del Portafolio', 'Max Drawdown Histórico', 'VaR (95%) USD', 'CVaR (95%) USD']
    metricas_valores = [f"{met['Retorno']:.2%}", f"{met['Volatilidad']:.2%}", f"{met['Sharpe']:.4f}", f"{met['Sortino']:.4f}",
                         f"{met['Beta_Port']:.2f}", f"{met['Max_DD']:.2%}", f"-${met['VaR']:,.2f}", f"-${met['CVaR']:,.2f}"]

    if met.get('Caveat_RF_DD'):
        metricas_nombres.append('Nota metodológica')
        metricas_valores.append('Max DD probablemente subestimado: incluye renta fija sin precio de mercado descargable')

    df_macro = pd.DataFrame({'Métrica': metricas_nombres, 'Valor': metricas_valores})

    df_micro = pd.DataFrame({
        'Ticker': tickers,
        'Peso Asignado': [f"{w:.2%}" for w in pesos_optimos],
        'Beta Individual': [f"{b:.2f}" for b in met['Betas_Ind']],
        'Aporte Riesgo (MRC)': [f"{mrc:.2%}" for mrc in met['MRC']]
    })

    with pd.ExcelWriter(f"{ruta_base}.xlsx", engine='openpyxl') as writer:
        df_macro.to_excel(writer, sheet_name='Vision Macro', index=False)
        df_micro.to_excel(writer, sheet_name='Descomposicion Micro', index=False)
        matriz_corr.to_excel(writer, sheet_name='Matriz Correlacion')

    plt.style.use('ggplot')
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Radiografía de Riesgo Quant: {nombre_radiografia}", fontsize=16, fontweight='bold')

    pesos_filtrados = [p for p in pesos_optimos if p > 0.001]
    tickers_filtrados = [tickers[i] for i in range(len(tickers)) if pesos_optimos[i] > 0.001]

    axs[0].pie(pesos_filtrados, labels=tickers_filtrados, autopct='%1.1f%%', startangle=90,
               colors=plt.cm.tab20.colors, wedgeprops={'edgecolor': 'white'})
    axs[0].set_title("Asignación de Capital Óptima")

    axs[1].axis('off')
    texto_kpi = (
        f"📊 KPIs DEL PORTAFOLIO\n\n"
        f"• Retorno Esperado (Anual): {met['Retorno']:.2%}\n"
        f"• Volatilidad Proyectada: {met['Volatilidad']:.2%}\n"
        f"• Ratio de Sharpe: {met['Sharpe']:.4f}\n"
        f"• Ratio de Sortino: {met['Sortino']:.4f}\n"
        f"• Riesgo de Mercado (Beta): {met['Beta_Port']:.2f}\n"
        f"• Peor Caída (Max DD): {met['Max_DD']:.2%}\n"
        f"• Pérdida Extrema (CVaR): -${met['CVaR']:,.2f} USD\n"
    )
    if met.get('Caveat_RF_DD'):
        texto_kpi += "\n⚠ Max DD subestimado (incluye renta fija sin precio de mercado)"

    axs[1].text(0.1, 0.5, texto_kpi, transform=axs[1].transAxes, fontsize=12,
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))

    plt.tight_layout()
    plt.savefig(f"{ruta_base}.png", dpi=300)
    plt.close()

    return f"{ruta_base}.xlsx", f"{ruta_base}.png"
