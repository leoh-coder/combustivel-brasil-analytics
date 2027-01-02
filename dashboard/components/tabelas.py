import pandas as pd


def tabela_estados(df: pd.DataFrame) -> pd.DataFrame:
    # cada linha de df é um mês de um estado; n_registros é o total de preços coletados no mês
    return (
        df.groupby("estado_sigla")
        .agg(**{
            "Preço Médio": ("preco_medio", "mean"),
            "Mínimo": ("preco_medio", "min"),
            "Máximo": ("preco_medio", "max"),
            "Desvio Padrão": ("preco_medio", "std"),
            "Registros": ("n_registros", "sum"),
        })
        .round(2)
        .sort_values("Preço Médio", ascending=False)
    )
