"""
diagnostico.py - Desglosa, ACTIVO POR ACTIVO, cómo el motor arma volatilidad y
retorno esperado con los datos previos al corte, y lo compara con lo que pasó después.
Replica las fórmulas de core/optimizer.py (calcular_modelos_predictivos).
Correr desde la raíz del proyecto:  python diagnostico.py
"""
import numpy as np
import pandas as pd
from arch import arch_model
import core.optimizer as opt

RF_RATE = 0.051


def diagnostico(ret_act, ret_mkt, tickers, fecha_corte, rf_rate=RF_RATE):
    corte = pd.Timestamp(fecha_corte)
    tr = ret_act.index < corte
    a, m = ret_act[tr], ret_mkt[tr]
    er_m, var_m = m.mean() * 252, m.var() * 252
    filas = {}
    for t in tickers:
        r100 = a[t] * 100
        res = arch_model(r100, mean='Constant', vol='Garch', p=1, q=1, dist='t').fit(disp='off')
        om = res.params.get('omega', 0)
        pers = res.params.get('alpha[1]', 0) + res.params.get('beta[1]', 0)
        convergio = getattr(res, 'convergence_flag', 0) == 0
        if not convergio:   # igual que el motor: si no converge, usa la varianza muestral
            var_inc = r100.var()
        else:
            var_inc = om / (1 - pers) if (pers < 1 and om > 0) else r100.var()
        vol_garch = np.sqrt(var_inc) / 100 * np.sqrt(252)

        beta = a[t].cov(m) * 252 / var_m
        er_log = rf_rate + beta * (er_m - rf_rate)
        er_arit = np.exp(er_log + 0.5 * vol_garch ** 2) - 1
        post = ret_act.loc[~tr, t]
        filas[t] = {
            'Vol muestral (train)': a[t].std() * np.sqrt(252),
            'Vol GARCH (modelo)': vol_garch,
            'Persistencia a+b': pers,
            'Convergio': float(convergio),
            'Beta': beta,
            'E[R] CAPM sin Jensen': np.exp(er_log) - 1,
            'E[R] modelo (con Jensen)': er_arit,
            'Retorno real (test)': np.exp(post.sum()) ** (252 / len(post)) - 1,
            'Vol real (test)': post.std() * np.sqrt(252),
        }
    return pd.DataFrame(filas).T


if __name__ == '__main__':
    TICKERS = ['SPY', 'EEM', 'GLD', 'XLV', 'XLF' , 'XLE', 'QQQ']   # los mismos del backtest
    FECHA_CORTE = '2023-01-01'                              # el mismo del backtest
    opt.LOOKBACK_YEARS = 10
    ret_act, ret_mkt, tickers = opt.obtener_datos(TICKERS)
    pd.options.display.float_format = '{:.3f}'.format
    pd.options.display.width = 250
    print(diagnostico(ret_act, ret_mkt, tickers, FECHA_CORTE))
