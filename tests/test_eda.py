import matplotlib

matplotlib.use("Agg")

import pandas as pd

from src.eda import agrupar_bandeiras, plot_bandeiras


def criar_bandeiras():
    # D aparece em mais meses, mas A e B têm mais registros
    return pd.DataFrame({
        "ano": 2024,
        "mes": [1, 1, 1, 1, 2, 3],
        "bandeira": ["A", "B", "C", "D", "D", "D"],
        "produto_padronizado": "Gasolina Comum",
        "preco_medio": [5.0, 6.0, 4.0, 8.0, 9.0, 10.0],
        "n_registros": [100, 50, 30, 10, 5, 5],
    })


def test_bandeiras_menores_viram_outras_com_media_ponderada():
    agrupado = agrupar_bandeiras(criar_bandeiras(), top_n=2)
    outras = agrupado[agrupado["bandeira"] == "Outras"]
    assert set(agrupado["bandeira"]) == {"A", "B", "Outras"}
    assert dict(zip(outras["mes"], outras["preco_medio"])) == {1: 5.0, 2: 9.0, 3: 10.0}


def test_grafico_mostra_8_bandeiras_e_outras_no_fim():
    df = pd.DataFrame({
        "ano": 2024,
        "mes": 1,
        "bandeira": list("ABCDEFGHIJ"),
        "produto_padronizado": "Gasolina Comum",
        "preco_medio": range(1, 11),
        "n_registros": range(100, 0, -10),
    })
    fig = plot_bandeiras(df)
    nomes = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert nomes == list("HGFEDCBA") + ["Outras"]
