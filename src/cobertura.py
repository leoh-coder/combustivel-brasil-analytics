import pandas as pd


def meses_faltando(df: pd.DataFrame) -> list:
    """Lista os (ano, mes) que não aparecem entre o primeiro e o último mês da série."""
    if df.empty:
        return []
    periodo = df["ano"].astype(int) * 12 + df["mes"].astype(int) - 1
    existentes = set(periodo)
    return [
        (p // 12, p % 12 + 1)
        for p in range(periodo.min(), periodo.max() + 1)
        if p not in existentes
    ]


def resumir_lacunas(faltando: list) -> list:
    """Agrupa meses seguidos em faixas, como '2014-03 a 2014-06'."""
    faixas = []
    inicio = anterior = None
    for ano, mes in faltando:
        atual = ano * 12 + mes - 1
        if inicio is None:
            inicio = anterior = atual
        elif atual == anterior + 1:
            anterior = atual
        else:
            faixas.append((inicio, anterior))
            inicio = anterior = atual
    if inicio is not None:
        faixas.append((inicio, anterior))

    def texto(p):
        return f"{p // 12}-{p % 12 + 1:02d}"

    return [texto(a) if a == b else f"{texto(a)} a {texto(b)}" for a, b in faixas]
