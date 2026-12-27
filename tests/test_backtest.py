import numpy as np
import pandas as pd
import pytest

from src.backtest import _prever_holt_winters, prever_origens, resumir_backtest, rodar_backtest
from src.ml import projetar_com_faixa


def criar_df(precos):
    datas = pd.date_range("2008-01-01", periods=len(precos), freq="MS")
    return pd.DataFrame({"ano": datas.year, "mes": datas.month, "preco_medio": precos})


@pytest.fixture(scope="module")
def passeio():
    rng = np.random.default_rng(11)
    return criar_df(4 * np.exp(np.cumsum(rng.normal(0, 0.02, 130))))


@pytest.fixture(scope="module")
def previsoes_passeio(passeio):
    return prever_origens(passeio)


def test_cada_horizonte_avalia_os_mesmos_36_meses(passeio, previsoes_passeio):
    esperado = list(pd.date_range("2008-01-01", periods=130, freq="MS")[-36:])
    for _, grupo in previsoes_passeio.groupby("horizonte"):
        assert grupo["data"].tolist() == esperado


def test_cada_horizonte_usa_a_previsao_do_mes_certo(passeio, previsoes_passeio):
    origem = pd.Timestamp("2017-01-01")
    corte = passeio[pd.to_datetime(dict(year=passeio["ano"], month=passeio["mes"], day=1)) <= origem]
    projecao = projetar_com_faixa(corte, meses_futuro=6)
    serie = pd.Series(corte["preco_medio"].values, index=pd.date_range("2008-01-01", origem, freq="MS"))
    holt_winters = _prever_holt_winters(serie, 6)

    linhas = previsoes_passeio[previsoes_passeio["origem"] == origem].set_index("horizonte")
    assert list(linhas.index) == [1, 3, 6]
    for h in (1, 3, 6):
        esperado = projecao.iloc[h - 1]
        assert linhas.loc[h, "data"] == esperado["data"]
        assert linhas.loc[h, "projecao"] == pytest.approx(esperado["preco_medio"])
        for faixa in ("inf_80", "sup_80", "inf_95", "sup_95"):
            assert linhas.loc[h, faixa] == pytest.approx(esperado[faixa])
        assert linhas.loc[h, "holt_winters"] == pytest.approx(holt_winters.iloc[h - 1])


def test_passeio_aleatorio_nao_da_vantagem_grande_ao_modelo(previsoes_passeio):
    resumo = resumir_backtest(previsoes_passeio)
    assert (resumo["mae_projecao"] > 0.8 * resumo["mae_ingenuo"]).all()


def test_ingenuo_sazonal_vai_bem_em_serie_sazonal():
    rng = np.random.default_rng(5)
    t = np.arange(130)
    df = criar_df(5 + 0.8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.02, 130))
    resumo = rodar_backtest(df, meses_teste=24)
    assert (resumo["mae_ingenuo_sazonal"] < 0.05).all()
    assert (resumo["mae_ingenuo_sazonal"] < 0.3 * resumo["mae_ingenuo"]).all()


def test_previsao_nao_muda_quando_o_futuro_muda(passeio):
    alterado = passeio.copy()
    alterado.loc[alterado.index[-6:], "preco_medio"] *= 3
    colunas = ["projecao", "holt_winters", "ingenuo", "ingenuo_sazonal", "inf_95", "sup_95"]
    corte = pd.Timestamp("2018-04-01")  # último mês antes da alteração

    def ate_o_corte(df):
        p = prever_origens(df, meses_teste=8)
        return p[p["origem"] <= corte][colunas].reset_index(drop=True)

    original = ate_o_corte(passeio)
    assert len(original) > 0
    pd.testing.assert_frame_equal(original, ate_o_corte(alterado))


def test_cobertura_conta_so_o_que_caiu_na_faixa():
    base = {"horizonte": 1, "projecao": 5.0, "holt_winters": 5.0, "ingenuo": 5.0,
            "ingenuo_sazonal": 5.0, "inf_80": 4.9, "sup_80": 5.1, "inf_95": 4.5, "sup_95": 5.5}
    previsoes = pd.DataFrame([{**base, "real": r} for r in (5.0, 5.05, 5.3, 6.0)])
    resumo = resumir_backtest(previsoes).iloc[0]
    assert resumo["cobertura_80"] == 0.5
    assert resumo["cobertura_95"] == 0.75
    assert resumo["mae_projecao"] == pytest.approx((0 + 0.05 + 0.3 + 1.0) / 4)


def test_mes_faltando_nao_conta_como_acerto(passeio):
    previsoes = prever_origens(passeio.drop(index=120), meses_teste=12)
    faltando = pd.Timestamp("2018-01-01")
    assert faltando not in previsoes["data"].tolist()
    assert faltando not in previsoes["origem"].tolist()
