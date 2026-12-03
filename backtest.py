"""
backtest.py - Validación out-of-sample del motor optimizer.py

Idea: el modelo se estima SOLO con datos anteriores a una fecha de corte (train),
se arman las carteras óptimas, y luego se mide cómo le fue a esas carteras en el
período posterior (test), que el modelo nunca vio.

No modifica optimizer.py: lo importa y reutiliza calcular_modelos_predictivos y
optimizar_cartera tal como están.

Alcance: SOLO activos con serie de precios descargable (acciones, ETFs).
Quedan fuera a propósito:
  - Renta fija manual (RENTA_FIJA_MANUAL): sus E_R son rendimientos de HOY, usarlos
    para "predecir" el pasado sería mirar el futuro (look-ahead).
  - Tickers de TICKERS_ARGENTINOS: el motor les suma RIESGO_PAIS (14% "actual"),
    una constante de hoy que distorsionaría un backtest histórico.
"""
import numpy as np
import pandas as pd
import scipy.stats as stats

import core.optimizer as opt

RF_RATE = 0.051


# ---------------------------------------------------------------------------
# Estimación y optimización (reutiliza el motor existente)
# ---------------------------------------------------------------------------
def armar_perfiles(ret_act, ret_mkt, tickers, rf_rate=RF_RATE):
    """Estima el modelo con los datos recibidos y devuelve las 3 carteras óptimas."""
    vector_er, cov = opt.calcular_modelos_predictivos(
        ret_act, ret_mkt, tickers, tickers, rf_rate=rf_rate)
    return opt.optimizar_cartera(tickers, vector_er, cov, None, True)


# ---------------------------------------------------------------------------
# Métricas realizadas (sobre datos que el modelo no vio)
# ---------------------------------------------------------------------------
def metricas_realizadas(r_diarios, rf_rate=RF_RATE):
    n = len(r_diarios)
    acum = (1 + r_diarios).cumprod()
    ret = acum.iloc[-1] ** (252 / n) - 1
    vol = r_diarios.std() * np.sqrt(252)
    return {
        'Retorno real': ret,
        'Vol real': vol,
        'Sharpe real': (ret - rf_rate) / vol if vol > 0 else np.nan,
        'Max DD real': (acum / acum.cummax() - 1).min(),
    }


def test_kupiec(r_diarios, vol_anual, conf=0.95):
    """
    Backtest del VaR diario paramétrico. Si el VaR al 95% es correcto, la pérdida
    real debería superarlo ~5% de los días. El test de Kupiec (razón de
    verosimilitud, chi-cuadrado con 1 g.l.) evalúa si la tasa observada de excesos
    es compatible con ese 5%. p-valor alto = no se rechaza el modelo.
    """
    p = 1 - conf
    var_1d = stats.norm.ppf(conf) * vol_anual / np.sqrt(252)
    N = len(r_diarios)
    x = int((r_diarios < -var_1d).sum())
    pi = x / N

    def loglik(q):
        a = (N - x) * np.log(1 - q) if (N - x) > 0 else 0.0
        b = x * np.log(q) if x > 0 else 0.0
        return a + b

    lr = max(-2 * (loglik(p) - loglik(pi)), 0.0)
    return {'Excesos VaR': pi, 'Esperado': p, 'p-valor Kupiec': 1 - stats.chi2.cdf(lr, 1)}


# ---------------------------------------------------------------------------
# 1) Backtest con un único corte train/test
# ---------------------------------------------------------------------------
def backtest_split(ret_act, ret_mkt, tickers, fecha_corte, rf_rate=RF_RATE):
    corte = pd.Timestamp(fecha_corte)
    train = ret_act.index < corte
    test = ~train

    perfiles = armar_perfiles(ret_act[train], ret_mkt[train], tickers, rf_rate)

    simples_test = (np.exp(ret_act[test]) - 1)[tickers]
    filas = {}
    for nombre, s in perfiles.items():
        w = s[tickers].values
        r_port = (simples_test * w).sum(axis=1)
        fila = {'Retorno modelo': s['Retorno'], 'Vol modelo': s['Volatilidad']}
        fila.update(metricas_realizadas(r_port, rf_rate))
        fila.update(test_kupiec(r_port, s['Volatilidad']))
        filas[nombre] = fila

    # Benchmarks: equiponderada y mercado (S&P 500)
    r_eq = simples_test.mean(axis=1)
    filas['Equiponderada'] = metricas_realizadas(r_eq, rf_rate)
    filas['S&P 500'] = metricas_realizadas(np.exp(ret_mkt[test]) - 1, rf_rate)

    pesos = pd.DataFrame({k: v[tickers] for k, v in perfiles.items()}).T
    return pd.DataFrame(filas).T, pesos


# ---------------------------------------------------------------------------
# 2) Backtest walk-forward: re-optimiza cada tanto con ventana móvil
# ---------------------------------------------------------------------------
def backtest_walk_forward(ret_act, ret_mkt, tickers, ventana_anios=3, paso_dias=63,
                          perfil='Balanceada', rf_rate=RF_RATE):
    """
    Cada `paso_dias` (63 ~ un trimestre) re-estima el modelo con los últimos
    `ventana_anios` años, arma la cartera y la mantiene hasta el siguiente corte.
    Devuelve la serie de retornos diarios de la estrategia completa.
    """
    simples = (np.exp(ret_act) - 1)[tickers]
    ventana = int(ventana_anios * 252)
    w_prev = np.full(len(tickers), 1 / len(tickers))
    partes = []

    for k in range(ventana, len(ret_act), paso_dias):
        try:
            perfiles = armar_perfiles(ret_act.iloc[k - ventana:k],
                                      ret_mkt.iloc[k - ventana:k], tickers, rf_rate)
            w_prev = perfiles[perfil][tickers].values
        except ValueError:
            pass  # si el solver no converge, se mantiene la cartera anterior
        tramo = simples.iloc[k:k + paso_dias]
        partes.append((tramo * w_prev).sum(axis=1))

    return pd.concat(partes)


def comparar_walk_forward(r_wf, ret_act, ret_mkt, tickers, rf_rate=RF_RATE):
    """
    Compara el walk-forward contra la cartera equiponderada y el S&P 500 sobre
    EXACTAMENTE las mismas fechas. Sin esto, el walk-forward no se puede juzgar:
    cubre un período distinto (y más largo) que el corte único.
    """
    idx = r_wf.index
    r_eq = (np.exp(ret_act.loc[idx, tickers]) - 1).mean(axis=1)
    r_sp = np.exp(ret_mkt.loc[idx]) - 1
    return pd.DataFrame({
        'Walk-forward (Balanceada)': metricas_realizadas(r_wf, rf_rate),
        'Equiponderada': metricas_realizadas(r_eq, rf_rate),
        'S&P 500': metricas_realizadas(r_sp, rf_rate),
    }).T



# ---------------------------------------------------------------------------
# Ejemplo de uso (requiere internet para yfinance)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    TICKERS = ['SPY', 'EEM', 'GLD', 'XLV', 'XLF' , 'XLE', 'QQQ']   # ajustá a tus activos
    FECHA_CORTE = '2021-01-01'

    opt.LOOKBACK_YEARS = 10   # ventana larga: train + test
    ret_act, ret_mkt, tickers = opt.obtener_datos(TICKERS)

    tabla, pesos = backtest_split(ret_act, ret_mkt, tickers, FECHA_CORTE)
    pd.options.display.float_format = '{:.3f}'.format
    pd.options.display.width = 200
    print("\n=== PESOS ESTIMADOS (solo con datos previos al corte) ===")
    print(pesos)
    print("\n=== MODELO vs REALIDAD (período posterior al corte) ===")
    print(tabla)

    r_wf = backtest_walk_forward(ret_act, ret_mkt, tickers)
    print("\n=== WALK-FORWARD vs BENCHMARKS (mismas fechas: %s a %s) ===" %
          (r_wf.index[0].date(), r_wf.index[-1].date()))
    print(comparar_walk_forward(r_wf, ret_act, ret_mkt, tickers))
