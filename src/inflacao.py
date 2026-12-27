import pandas as pd
import requests

from src.utils import DATA_EXTERNAL, setup_logger

logger = setup_logger("inflacao")

URL_IPCA = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.433/dados?formato=json"
CAMINHO_IPCA = DATA_EXTERNAL / "ipca.parquet"


def obter_ipca() -> pd.DataFrame:
    """Variação mensal do IPCA em % (série 433 do SGS, Banco Central)."""
    logger.info("Buscando IPCA mensal (BCB)...")
    try:
        resposta = requests.get(URL_IPCA, timeout=60)
        resposta.raise_for_status()
        df = pd.DataFrame(resposta.json())
        df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["ipca_pct"] = pd.to_numeric(df["valor"], errors="coerce")
    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        logger.warning(f"Falha ao obter o IPCA: {e}")
        return pd.DataFrame(columns=["data", "ipca_pct"])

    df = df.dropna(subset=["ipca_pct"])[["data", "ipca_pct"]]
    df = df.sort_values("data").reset_index(drop=True)
    logger.info(f"IPCA: {len(df)} meses obtidos")
    return df


def salvar_ipca() -> None:
    df = obter_ipca()
    if df.empty:
        logger.warning("IPCA não foi atualizado; fica valendo o arquivo anterior, se existir.")
        return
    df.to_parquet(CAMINHO_IPCA, index=False)
    logger.info(f"IPCA salvo: {CAMINHO_IPCA}")


def calcular_preco_real(
    df: pd.DataFrame,
    df_ipca: pd.DataFrame,
    coluna_preco: str = "preco_medio",
) -> pd.DataFrame:
    """Acrescenta preco_real: o preço em reais do último mês disponível do IPCA.

    Meses sem IPCA publicado ficam com preco_real vazio.
    """
    if df_ipca.empty:
        raise ValueError("Sem dados de IPCA para calcular o preço real.")

    ipca = df_ipca.sort_values("data")
    indice = (1 + ipca["ipca_pct"] / 100).cumprod()
    fator = pd.Series(
        (indice.iloc[-1] / indice).values,
        index=ipca["data"].dt.year * 12 + ipca["data"].dt.month,
    )

    df = df.copy()
    periodo = df["ano"].astype(int) * 12 + df["mes"].astype(int)
    df["preco_real"] = df[coluna_preco] * periodo.map(fator)
    return df
