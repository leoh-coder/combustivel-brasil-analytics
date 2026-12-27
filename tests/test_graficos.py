import pandas as pd

from dashboard.components.charts import grafico_previsao

DATAS = pd.date_range("2025-01-01", periods=6, freq="MS")


def criar_historico():
    return pd.DataFrame({"data": DATAS[:3], "preco_medio": [6.0, 6.1, 6.2]})


def criar_projecao():
    return pd.DataFrame({
        "data": DATAS[3:], "preco_medio": [6.2, 6.2, 6.2],
        "inf_80": [6.1, 6.0, 5.9], "sup_80": [6.3, 6.4, 6.5],
        "inf_95": [6.0, 5.9, 5.8], "sup_95": [6.4, 6.5, 6.6],
    })


def test_faixa_desenhada_vai_do_limite_superior_ao_inferior():
    fig = grafico_previsao(criar_historico(), criar_projecao())
    faixa = next(t for t in fig.data if t.name == "Faixa de 95%")
    assert list(faixa.y) == [6.4, 6.5, 6.6, 5.8, 5.9, 6.0]
    assert faixa.fill == "toself"


def test_sem_colunas_de_faixa_desenha_so_as_linhas():
    projecao = criar_projecao()[["data", "preco_medio"]]
    fig = grafico_previsao(criar_historico(), projecao)
    assert [t.name for t in fig.data] == ["Histórico", "Projeção"]
