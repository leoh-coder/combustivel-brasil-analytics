"""Testa se dólar e Brent dos meses anteriores ajudam a prever a variação mensal
do preço real da gasolina comum.

    python scripts/experimento_dolar_brent.py

Precisa do ETL rodado e do dólar, Brent e IPCA em data/external.
Compara os mesmos modelos com e sem a variação do dólar e do Brent nos 3 meses
anteriores, em 5 janelas de tempo. Só conta como melhora se o melhor modelo com
dólar e Brent errar pelo menos 5% menos que o melhor ingênuo e ganhar dele em
3 das 5 janelas.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from src.inflacao import calcular_preco_real
from src.ml import preparar_features_temporais, treinar_modelo_previsao
from src.utils import DATA_EXTERNAL, DATA_PROCESSED

GANHO_MINIMO = 0.05
JANELAS_MINIMAS = 3
JANELAS = ["j1", "j2", "j3", "j4", "j5"]
FONTES = {"dolar": "cotacao_venda", "brent": "preco_brent_usd"}


def carregar():
    preco = pd.read_parquet(DATA_PROCESSED / "agg_mensal_nacional.parquet")
    preco = preco[preco["produto_padronizado"] == "Gasolina Comum"]
    preco = preco[["ano", "mes", "preco_medio"]].sort_values(["ano", "mes"]).reset_index(drop=True)
    ipca = pd.read_parquet(DATA_EXTERNAL / "ipca.parquet")
    diarios = {
        "dolar": pd.read_parquet(DATA_EXTERNAL / "cotacao_dolar.parquet"),
        "brent": pd.read_parquet(DATA_EXTERNAL / "preco_brent.parquet"),
    }
    return preco, ipca, diarios


def montar_tabela(preco, ipca, diarios):
    """Devolve a tabela de features e os nomes das colunas de dólar e Brent."""
    real = calcular_preco_real(preco, ipca)[["ano", "mes", "preco_real"]]
    df = preparar_features_temporais(real, coluna_preco="preco_real", lags=6)
    meses = pd.PeriodIndex(pd.to_datetime(dict(year=df["ano"], month=df["mes"], day=1)), freq="M")

    extras = []
    for nome, coluna in FONTES.items():
        diario = diarios[nome]
        mensal = diario.groupby(diario["data"].dt.to_period("M"))[coluna].mean()
        mensal = mensal.reindex(pd.period_range(mensal.index.min(), mensal.index.max(), freq="M"))
        variacao = mensal.pct_change(fill_method=None)
        for atraso in (1, 2, 3):
            # src/ml.py só usa a coluna como feature se ela começar com variacao_pct_
            extra = f"variacao_pct_{nome}_lag{atraso}"
            df[extra] = variacao.reindex(meses - atraso).values
            extras.append(extra)
    return df, extras


def mae_por_janela(modelo, X, y):
    return [
        mean_absolute_error(y.iloc[teste], clone(modelo).fit(X.iloc[treino], y.iloc[treino]).predict(X.iloc[teste]))
        for treino, teste in TimeSeriesSplit(n_splits=5).split(X)
    ]


def comparar(preco, ipca, diarios):
    """MAE de cada modelo por janela, com a média e o desvio."""
    df, extras = montar_tabela(preco, ipca, diarios)
    y = df["variacao_pct"]
    testes = [teste for _, teste in TimeSeriesSplit(n_splits=5).split(df)]
    ultima = df["lag_1"] / df["lag_2"] - 1

    maes = {
        "Ingênuo variação zero": [y.iloc[t].abs().mean() for t in testes],
        "Ingênuo última variação": [mean_absolute_error(y.iloc[t], ultima.iloc[t]) for t in testes],
    }
    for rotulo, tabela in (("sem", df.drop(columns=extras)), ("com", df)):
        for nome, tipo in (("RF", "random_forest"), ("GB", "gradient_boosting")):
            r = treinar_modelo_previsao(tabela, coluna_preco="preco_real", modelo_tipo=tipo)
            maes[f"{nome} {rotulo} dólar/Brent"] = mae_por_janela(r["modelo"], tabela[r["features"]], y)
        maes[f"Linear {rotulo} dólar/Brent"] = mae_por_janela(LinearRegression(), tabela[r["features"]], y)

    resultado = pd.DataFrame(maes, index=JANELAS).T
    resultado.insert(0, "media", resultado[JANELAS].mean(axis=1))
    resultado.insert(1, "desvio", resultado[JANELAS].std(axis=1, ddof=0))
    return resultado


def main():
    tabela = comparar(*carregar())
    print("\nMAE da variação mensal do preço real")
    print(tabela.to_string(float_format="{:.6f}".format))

    ingenuo = tabela[tabela.index.str.startswith("Ingênuo")]["media"].idxmin()
    com = tabela[tabela.index.str.contains(" com ")]["media"].idxmin()
    ganho = 1 - tabela.loc[com, "media"] / tabela.loc[ingenuo, "media"]
    vitorias = int((tabela.loc[com, JANELAS] < tabela.loc[ingenuo, JANELAS]).sum())
    print(f"\nMelhor ingênuo: {ingenuo}. Melhor com dólar e Brent: {com}.")
    print(f"Redução do MAE médio: {ganho:.2%}. Janelas ganhas: {vitorias} de 5.")
    melhorou = ganho >= GANHO_MINIMO and vitorias >= JANELAS_MINIMAS
    print("Dólar e Brent melhoraram a previsão." if melhorou else "Dólar e Brent não melhoraram a previsão.")


if __name__ == "__main__":
    main()
