import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.tree import DecisionTreeRegressor

from scripts import experimento_dolar_brent as experimento

MESES = pd.date_range("2018-01-01", periods=60, freq="MS")


@pytest.fixture
def dados():
    sorteio = np.random.default_rng(0)
    preco = pd.DataFrame({
        "ano": MESES.year,
        "mes": MESES.month,
        "preco_medio": 5 + sorteio.normal(0, 0.05, 60).cumsum(),
    })
    ipca = pd.DataFrame({"data": MESES, "ipca_pct": 0.4})
    dias = pd.date_range("2017-06-01", MESES[-1], freq="B")
    diarios = {
        "dolar": pd.DataFrame({"data": dias, "cotacao_venda": sorteio.uniform(4, 6, len(dias))}),
        "brent": pd.DataFrame({"data": dias, "preco_brent_usd": sorteio.uniform(60, 90, len(dias))}),
    }
    return preco, ipca, diarios


def test_script_roda_e_devolve_a_tabela(dados, monkeypatch, capsys):
    tabela = experimento.comparar(*dados)
    assert list(tabela.columns) == ["media", "desvio", "j1", "j2", "j3", "j4", "j5"]
    assert len(tabela) == 8
    assert tabela.notna().all().all()
    # os modelos "com" precisam ter recebido as colunas a mais
    assert tabela.loc["Linear com dólar/Brent", "media"] != tabela.loc["Linear sem dólar/Brent", "media"]

    monkeypatch.setattr(experimento, "carregar", lambda: dados)
    monkeypatch.setattr(experimento, "comparar", lambda *args: tabela)
    experimento.main()
    assert tabela.to_string(float_format="{:.6f}".format) in capsys.readouterr().out


def test_ingenuos_conferem_com_a_conta_direta(dados):
    df, _ = experimento.montar_tabela(*dados)
    tabela = experimento.comparar(*dados)
    _, teste = list(TimeSeriesSplit(n_splits=5).split(df))[-1]
    variacao = df["variacao_pct"]
    assert tabela.loc["Ingênuo variação zero", "j5"] == pytest.approx(variacao.iloc[teste].abs().mean())
    erro = (variacao - variacao.shift(1)).iloc[teste].abs().mean()
    assert tabela.loc["Ingênuo última variação", "j5"] == pytest.approx(erro)


def test_modelo_nao_treina_na_janela_de_teste():
    # a árvore decora o treino: se visse a janela de teste, o erro seria zero
    sorteio = np.random.default_rng(0)
    X = pd.DataFrame({"x": sorteio.normal(size=60)})
    y = pd.Series(sorteio.normal(size=60))
    assert min(experimento.mae_por_janela(DecisionTreeRegressor(random_state=0), X, y)) > 0.1


@pytest.mark.parametrize("mae_com, frase", [
    (0.90, "Dólar e Brent melhoraram"),
    (0.97, "Dólar e Brent não melhoraram"),
    (1.10, "Dólar e Brent não melhoraram"),
])
def test_conclusao_segue_o_criterio(mae_com, frase, monkeypatch, capsys):
    colunas = ["media", "desvio", *experimento.JANELAS]
    tabela = pd.DataFrame(
        [[1.0] * 7, [mae_com] * 7],
        index=["Ingênuo variação zero", "Linear com dólar/Brent"], columns=colunas,
    )
    monkeypatch.setattr(experimento, "carregar", lambda: ())
    monkeypatch.setattr(experimento, "comparar", lambda *args: tabela)
    experimento.main()
    assert frase in capsys.readouterr().out


def test_dolar_do_proprio_mes_nao_entra_nas_features(dados):
    preco, ipca, diarios = dados
    antes, extras = experimento.montar_tabela(preco, ipca, diarios)
    dolar = diarios["dolar"].copy()
    dolar.loc[dolar["data"] >= MESES[-1], "cotacao_venda"] *= 2
    depois, _ = experimento.montar_tabela(preco, ipca, {**diarios, "dolar": dolar})
    pd.testing.assert_frame_equal(antes[extras], depois[extras])

    dolar.loc[dolar["data"] >= MESES[-2], "cotacao_venda"] *= 2
    depois, _ = experimento.montar_tabela(preco, ipca, {**diarios, "dolar": dolar})
    assert depois["variacao_pct_dolar_lag1"].iloc[-1] != antes["variacao_pct_dolar_lag1"].iloc[-1]
