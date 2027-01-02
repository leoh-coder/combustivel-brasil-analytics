import pandas as pd

from dashboard.components.filters import aplicar_filtros
from dashboard.components.tabelas import tabela_estados


def criar_mensal():
    return pd.DataFrame({
        "ano": [2023, 2024, 2024, 2024, 2024],
        "mes": [12, 1, 2, 1, 1],
        "estado_sigla": ["SP", "SP", "SP", "AC", "SP"],
        "produto_padronizado": ["Gasolina Comum"] * 4 + ["Etanol"],
        "preco_medio": [9.0, 5.0, 6.0, 7.0, 3.0],
        "n_registros": [1000, 100, 50, 30, 500],
    })


def test_registros_soma_as_coletas_e_nao_os_meses():
    tabela = tabela_estados(aplicar_filtros(criar_mensal(), "Gasolina Comum", periodo=(2024, 2024)))
    assert tabela["Registros"].to_dict() == {"AC": 30, "SP": 150}


def test_precos_sao_dos_meses_e_o_mais_caro_vem_primeiro():
    tabela = tabela_estados(aplicar_filtros(criar_mensal(), "Gasolina Comum", periodo=(2024, 2024)))
    assert list(tabela.index) == ["AC", "SP"]
    assert tabela.loc["SP"].to_dict() == {
        "Preço Médio": 5.5, "Mínimo": 5.0, "Máximo": 6.0, "Desvio Padrão": 0.71, "Registros": 150,
    }
