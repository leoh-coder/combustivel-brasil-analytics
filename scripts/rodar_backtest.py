"""Roda o backtest da projeção da gasolina comum e salva a tabela em data/processed.

    python scripts/rodar_backtest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.backtest import rodar_backtest
from src.inflacao import CAMINHO_IPCA, calcular_preco_real
from src.utils import DATA_PROCESSED


def main():
    df = pd.read_parquet(DATA_PROCESSED / "agg_mensal_nacional.parquet")
    df = df[df["produto_padronizado"] == "Gasolina Comum"].sort_values(["ano", "mes"])
    ultimo = df.iloc[-1]
    print(f"Série: {len(df)} meses, até {int(ultimo['ano'])}-{int(ultimo['mes']):02d}")

    tabelas = {"nominal": rodar_backtest(df)}
    if CAMINHO_IPCA.exists():
        df = calcular_preco_real(df, pd.read_parquet(CAMINHO_IPCA))
        tabelas["real"] = rodar_backtest(df, coluna_preco="preco_real")

    for nome, tabela in tabelas.items():
        print(f"\nPreço {nome} (R$/litro)")
        print(tabela.to_string(index=False, float_format="{:.4f}".format))

    destino = DATA_PROCESSED / "backtest_gasolina.csv"
    pd.concat(tabelas, names=["preco"]).reset_index(level=0).to_csv(destino, index=False)
    print(f"\nSalvo em {destino}")


if __name__ == "__main__":
    main()
