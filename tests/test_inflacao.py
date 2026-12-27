from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from src.inflacao import calcular_preco_real, obter_ipca


def criar_precos(n_meses=24, preco=5.0):
    datas = pd.date_range("2020-01-01", periods=n_meses, freq="MS")
    return pd.DataFrame({"ano": datas.year, "mes": datas.month, "preco_medio": preco})


def criar_ipca(n_meses=24, pct=0.5):
    return pd.DataFrame({
        "data": pd.date_range("2020-01-01", periods=n_meses, freq="MS"),
        "ipca_pct": pct,
    })


class TestPrecoReal:
    def test_inflacao_positiva_deixa_o_preco_real_decrescente(self):
        real = calcular_preco_real(criar_precos(), criar_ipca())["preco_real"]
        assert (real.diff().dropna() < 0).all()

    def test_ultimo_mes_do_ipca_e_a_base(self):
        real = calcular_preco_real(criar_precos(), criar_ipca())["preco_real"]
        assert real.iloc[-1] == pytest.approx(5.0)
        assert real.iloc[-2] == pytest.approx(5.0 * 1.005)

    def test_sem_inflacao_real_igual_ao_nominal(self):
        df = calcular_preco_real(criar_precos(), criar_ipca(pct=0.0))
        pd.testing.assert_series_equal(df["preco_real"], df["preco_medio"], check_names=False)

    def test_mes_sem_ipca_fica_vazio(self):
        df = calcular_preco_real(criar_precos(12), criar_ipca(10))
        assert df["preco_real"].notna().tolist() == [True] * 10 + [False] * 2

    def test_nao_depende_da_ordem_das_linhas(self):
        df = criar_precos()
        real = calcular_preco_real(df.iloc[::-1], criar_ipca())["preco_real"].sort_index()
        pd.testing.assert_series_equal(real, calcular_preco_real(df, criar_ipca())["preco_real"])

    def test_ipca_vazio_da_erro_claro(self):
        with pytest.raises(ValueError, match="IPCA"):
            calcular_preco_real(criar_precos(), criar_ipca(0))


class TestObterIpca:
    @patch("src.inflacao.requests.get")
    def test_converte_data_e_valor(self, mock_get):
        resposta = MagicMock()
        resposta.json.return_value = [
            {"data": "01/02/2024", "valor": "0.83"},
            {"data": "01/01/2024", "valor": "0.42"},
        ]
        mock_get.return_value = resposta
        df = obter_ipca()
        assert df["data"].tolist() == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01")]
        assert df["ipca_pct"].tolist() == [0.42, 0.83]

    @patch("src.inflacao.requests.get")
    def test_retorna_vazio_quando_a_api_falha(self, mock_get):
        mock_get.side_effect = requests.exceptions.ConnectionError("timeout")
        assert obter_ipca().empty
