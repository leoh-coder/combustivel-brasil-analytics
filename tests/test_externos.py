import os
import time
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


def envelhecer(pasta, dias):
    quando = time.time() - dias * 86400
    for nome in ("cotacao_dolar.parquet", "preco_brent.parquet"):
        os.utime(pasta / nome, (quando, quando))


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
    def test_arquivo_recente_nao_baixa(self, dolar, brent, pasta):
        envelhecer(pasta, 29)
        atualizar_dados.baixar_externos()
        dolar.assert_not_called()
        brent.assert_not_called()

    def test_arquivo_com_mais_de_30_dias_baixa_de_novo(self, dolar, brent, pasta):
        envelhecer(pasta, 31)
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (12, 12)

    def test_arquivo_faltando_baixa(self, dolar, brent, pasta):
        (pasta / "preco_brent.parquet").unlink()
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (12, 12)

    def test_falha_mantem_o_arquivo_anterior(self, dolar, brent, pasta):
        dolar.return_value = criar_dolar(0)
        brent.return_value = criar_brent(0)
        envelhecer(pasta, 31)
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (10, 10)

    def test_download_sem_um_dos_anos_nao_substitui(self, dolar, brent, pasta):
        completo = criar_dolar(400)
        completo.to_parquet(pasta / "cotacao_dolar.parquet")
        dolar.return_value = completo[completo["data"].dt.year == 2024]
        envelhecer(pasta, 31)
        atualizar_dados.baixar_externos()
        assert linhas(pasta) == (400, 12)


@patch("src.scraping.pd.read_csv", side_effect=URLError("sem rede"))
@patch("src.scraping.pd.read_excel", side_effect=URLError("sem rede"))
def test_brent_sem_rede_devolve_vazio(excel, csv):
    assert scraping.obter_preco_brent().empty
