import numpy as np
import pandas as pd
import pytest

from src.ml import projetar_com_faixa


def criar_passeio(n_meses=120, semente=3):
    rng = np.random.default_rng(semente)
    datas = pd.date_range("2010-01-01", periods=n_meses, freq="MS")
    precos = 4 * np.exp(np.cumsum(rng.normal(0, 0.02, n_meses)))
    return pd.DataFrame({"ano": datas.year, "mes": datas.month, "preco_medio": precos})


class TestProjecaoComFaixa:
    def test_faixa_de_95_contem_a_de_80(self):
        p = projetar_com_faixa(criar_passeio(), meses_futuro=6)
        assert (p["inf_95"] < p["inf_80"]).all()
        assert (p["sup_95"] > p["sup_80"]).all()

    def test_valor_central_fica_dentro_da_faixa(self):
        p = projetar_com_faixa(criar_passeio(), meses_futuro=6)
        assert (p["inf_80"] < p["preco_medio"]).all()
        assert (p["preco_medio"] < p["sup_80"]).all()
        assert (p["inf_95"] > 0).all()

    def test_faixa_abre_com_o_horizonte(self):
        p = projetar_com_faixa(criar_passeio(), meses_futuro=6)
        for nivel in (80, 95):
            largura = p[f"sup_{nivel}"] - p[f"inf_{nivel}"]
            assert largura.iloc[5] > largura.iloc[0]

    def test_comeca_no_mes_seguinte_ao_ultimo_preco(self):
        p = projetar_com_faixa(criar_passeio(120), meses_futuro=3)
        assert p["data"].tolist() == list(pd.date_range("2020-01-01", periods=3, freq="MS"))

    def test_largura_da_faixa_bate_com_o_nivel(self):
        # num passeio com desvio de 2% ao mês, 80% e 95% ficam a 1,28 e 1,96 desvios
        p = projetar_com_faixa(criar_passeio(400), meses_futuro=1).iloc[0]
        for nivel, z in [(80, 1.28), (95, 1.96)]:
            desvio = np.log(p[f"sup_{nivel}"] / p[f"inf_{nivel}"]) / (2 * z)
            assert desvio == pytest.approx(0.02, rel=0.15)

    def test_primeira_variacao_parte_do_ultimo_preco(self):
        df = criar_passeio()
        p = projetar_com_faixa(df)
        ultimo = df["preco_medio"].iloc[-1]
        assert p["variacao_prevista"].iloc[0] == pytest.approx(p["preco_medio"].iloc[0] / ultimo - 1)

    def test_aceita_mes_faltando(self):
        df = criar_passeio().drop(index=60)
        assert projetar_com_faixa(df)["preco_medio"].notna().all()

    @pytest.mark.parametrize("meses", [0, 7, 12])
    def test_nao_projeta_fora_do_limite(self, meses):
        with pytest.raises(ValueError, match="6 meses"):
            projetar_com_faixa(criar_passeio(), meses_futuro=meses)

    def test_serie_curta_da_erro_claro(self):
        with pytest.raises(ValueError, match="pelo menos"):
            projetar_com_faixa(criar_passeio(20))
