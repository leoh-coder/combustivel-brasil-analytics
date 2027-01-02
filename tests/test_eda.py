import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.eda import agrupar_bandeiras, padronizar_bandeiras, plot_bandeiras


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


def test_nomes_da_mesma_empresa_viram_um_so():
    df = pd.DataFrame({
        "ano": 2023,
        "mes": 7,
        "bandeira": ["PETROBRAS DISTRIBUIDORA S.A.", "VIBRA ENERGIA", "VIBRA", "ALESAT", "ALE",
                     "TOTAL BRASIL", "TOTALENERGIES"],
        "preco_medio": [4.0, 5.0, 7.0, 6.0, 5.0, 4.0, 6.0],
        "n_registros": [10, 10, 20, 30, 10, 5, 15],
    })
    agrupado = agrupar_bandeiras(padronizar_bandeiras(df)).set_index("bandeira")
    assert agrupado["preco_medio"].to_dict() == {"ALE": 5.75, "TOTALENERGIES": 5.5, "VIBRA": 5.75}
    assert agrupado["n_registros"].to_dict() == {"ALE": 40, "TOTALENERGIES": 20, "VIBRA": 40}


@pytest.mark.parametrize("nome", [
    "BRANCA", "IPIRANGA", "CBPI", "RAIZEN", "RAIZEN MIME", "COSAN LUBRIFICANTES",
    "PETROBRASIL", "PETROBAHIA", "ALE COMBUSTIVEIS", "SATELITE", "FEDERAL ENERGIA",
])
def test_empresas_diferentes_ou_em_duvida_ficam_separadas(nome):
    df = pd.DataFrame({"bandeira": [nome, None]})
    assert padronizar_bandeiras(df)["bandeira"].tolist() == [nome, None]
