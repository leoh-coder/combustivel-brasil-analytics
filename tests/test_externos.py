from unittest.mock import patch
from urllib.error import URLError

import pandas as pd
import pytest

from scripts import atualizar_dados
from src import scraping


def criar_dolar(n):
    return pd.DataFrame({
        "data": pd.date_range("2024-01-01", periods=n),
        "cotacao_compra": 5.0,
        "cotacao_venda": 5.1,
    })


def criar_brent(n):
    return pd.DataFrame({
        "data": pd.date_range("2024-01-01", periods=n),
        "preco_brent_usd": 80.0,
    })


def passar_dias(monkeypatch, dias):
    ultimo_dia = criar_dolar(10)["data"].max()
    monkeypatch.setattr(atualizar_dados, "hoje", lambda: ultimo_dia + pd.Timedelta(days=dias))


@pytest.fixture
def pasta(tmp_path, monkeypatch):
    monkeypatch.setattr(atualizar_dados, "DATA_EXTERNAL", tmp_path)
    monkeypatch.setattr(scraping, "DATA_EXTERNAL", tmp_path)
    monkeypatch.setattr("src.inflacao.salvar_ipca", lambda: None)
    criar_dolar(10).to_parquet(tmp_path / "cotacao_dolar.parquet")
    criar_brent(10).to_parquet(tmp_path / "preco_brent.parquet")
    return tmp_path


def linhas(pasta):
    return (
        len(pd.read_parquet(pasta / "cotacao_dolar.parquet")),
        len(pd.read_parquet(pasta / "preco_brent.parquet")),
    )


@patch("src.scraping.obter_preco_brent", return_value=criar_brent(12))
@patch("src.scraping.obter_cotacao_dolar", return_value=criar_dolar(12))
class TestBaixarExternos:
    def test_arquivo_recente_nao_baixa(self, dolar, brent, pasta, monkeypatch):
        passar_dias(monkeypatch, 29)
        atualizar_dados.baixar_externos()
        dolar.assert_not_called()
        brent.assert_not_called()

    def test_arquivo_com_mais_de_30_dias_baixa_de_novo(self, dolar, brent, pasta, monkeypatch):
        passar_dias(monkeypatch, 31)
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (12, 12)

    def test_arquivo_faltando_baixa(self, dolar, brent, pasta):
        (pasta / "preco_brent.parquet").unlink()
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (12, 12)

    def test_falha_mantem_o_arquivo_anterior(self, dolar, brent, pasta, monkeypatch):
        dolar.return_value = criar_dolar(0)
        brent.return_value = criar_brent(0)
        passar_dias(monkeypatch, 31)
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (10, 10)

    def test_download_sem_um_dos_anos_mantem_o_ano(self, dolar, brent, pasta, monkeypatch):
        completo = criar_dolar(400)
        completo.to_parquet(pasta / "cotacao_dolar.parquet")
        dolar.return_value = completo[completo["data"].dt.year == 2024]
        passar_dias(monkeypatch, 31)
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (400, 12)

    def test_download_sem_os_dias_recentes_tenta_de_novo(self, dolar, brent, pasta, monkeypatch):
        dolar.return_value = criar_dolar(5)
        passar_dias(monkeypatch, 31)
        atualizar_dados.baixar_externos()
        atualizar_dados.baixar_externos()
        assert dolar.call_count == 2


@patch("src.scraping.pd.read_csv", side_effect=URLError("sem rede"))
@patch("src.scraping.pd.read_excel", side_effect=URLError("sem rede"))
def test_brent_sem_rede_devolve_vazio(excel, csv):
    assert scraping.obter_preco_brent().empty


@pytest.mark.parametrize("nome, criar, coluna", [
    ("cotacao_dolar.parquet", criar_dolar, "cotacao_venda"),
    ("preco_brent.parquet", criar_brent, "preco_brent_usd"),
])
class TestJuntarComArquivoAnterior:
    def salvar(self, pasta, nome, novo):
        if nome == "cotacao_dolar.parquet":
            scraping.salvar_dados_externos(novo, criar_brent(0))
        else:
            scraping.salvar_dados_externos(criar_dolar(0), novo)
        return pd.read_parquet(pasta / nome)

    def test_dias_faltando_sao_mantidos_e_valor_novo_vence(self, pasta, nome, criar, coluna):
        antigo = criar(10)
        novo = antigo.drop(index=[3, 4]).assign(**{coluna: 1.0})
        salvo = self.salvar(pasta, nome, novo)
        assert list(salvo["data"]) == list(antigo["data"])
        assert list(salvo.loc[[3, 4], coluna]) == list(antigo.loc[[3, 4], coluna])
        assert (salvo.drop(index=[3, 4])[coluna] == 1.0).all()

    def test_arquivo_completo_substitui_o_antigo(self, pasta, nome, criar, coluna):
        novo = criar(10).assign(**{coluna: 1.0})
        pd.testing.assert_frame_equal(self.salvar(pasta, nome, novo), novo)

    def test_datas_a_mais_entram(self, pasta, nome, criar, coluna):
        novo = criar(15)
        pd.testing.assert_frame_equal(self.salvar(pasta, nome, novo), novo)
