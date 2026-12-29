import numpy as np
import pandas as pd
import pytest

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
