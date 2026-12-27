import warnings

import numpy as np
import pandas as pd

from src.ml import _projetar_serie, _serie_mensal_com_buracos
from src.utils import setup_logger

logger = setup_logger("backtest")

HORIZONTES = (1, 3, 6)
MESES_TREINO_HW = 60  # mesma janela usada em treinar_holt_winters
MIN_MESES_TREINO = 36


def _prever_holt_winters(historico: pd.Series, meses: int) -> pd.Series:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    treino = historico.iloc[-MESES_TREINO_HW:].asfreq("MS")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ajuste = ExponentialSmoothing(
            treino, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
        ).fit(optimized=True, remove_bias=True)
    return ajuste.forecast(meses)


def prever_origens(
    df: pd.DataFrame,
    coluna_preco: str = "preco_medio",
    horizontes: tuple = HORIZONTES,
    meses_teste: int = 36,
) -> pd.DataFrame:
    """Previsões de cada modelo para os últimos meses da série, com origem móvel.

    Para cada mês-alvo e horizonte h, os modelos só veem a série até h meses antes.
    Todos os horizontes são avaliados nos mesmos meses-alvo.
    """
    serie = _serie_mensal_com_buracos(df, coluna_preco)
    maior = max(horizontes)
    n = len(serie)
    primeira_origem = n - meses_teste - maior
    if primeira_origem + 1 < MIN_MESES_TREINO:
        raise ValueError(
            f"Série com {n} meses é curta para testar {meses_teste} meses com horizonte {maior}."
        )

    linhas = []
    for origem in range(primeira_origem, n - min(horizontes)):
        alvos = [h for h in horizontes if n - meses_teste <= origem + h < n]
        # sem o preço do mês de origem não há de onde partir
        if not alvos or pd.isna(serie.iloc[origem]):
            continue
        historico = serie.iloc[: origem + 1].interpolate(method="linear")
        projecao = _projetar_serie(historico, max(alvos))
        holt_winters = _prever_holt_winters(historico, max(alvos))

        for h in alvos:
            linhas.append({
                "horizonte": h,
                "origem": serie.index[origem],
                "data": serie.index[origem + h],
                "real": serie.iloc[origem + h],
                "projecao": projecao["preco_medio"].iloc[h - 1],
                "holt_winters": holt_winters.iloc[h - 1],
                "ingenuo": serie.iloc[origem],
                "ingenuo_sazonal": historico.iloc[origem + h - 12],
                **projecao[["inf_80", "sup_80", "inf_95", "sup_95"]].iloc[h - 1].to_dict(),
            })
    return pd.DataFrame(linhas).dropna(subset=["real"])


def resumir_backtest(previsoes: pd.DataFrame) -> pd.DataFrame:
    """MAE de cada modelo e fração dos preços reais que caiu dentro de cada faixa."""
    linhas = []
    for h, grupo in previsoes.groupby("horizonte"):
        linha = {"horizonte": h, "n": len(grupo)}
        for modelo in ["projecao", "holt_winters", "ingenuo", "ingenuo_sazonal"]:
            linha[f"mae_{modelo}"] = (grupo["real"] - grupo[modelo]).abs().mean()
        for nivel in (80, 95):
            dentro = grupo["real"].between(grupo[f"inf_{nivel}"], grupo[f"sup_{nivel}"])
            linha[f"cobertura_{nivel}"] = np.mean(dentro)
        linhas.append(linha)
    return pd.DataFrame(linhas)


def rodar_backtest(df: pd.DataFrame, coluna_preco: str = "preco_medio", **kwargs) -> pd.DataFrame:
    resumo = resumir_backtest(prever_origens(df, coluna_preco, **kwargs))
    logger.info(f"Backtest concluído: {len(resumo)} horizontes")
    return resumo
