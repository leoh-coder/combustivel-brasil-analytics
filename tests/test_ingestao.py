from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from src import ingestao
from src.cobertura import meses_faltando, resumir_lacunas


class RespostaFalsa:
    """Resposta simulada. Se cortar_em for dado, a conexão cai nesse byte."""

    def __init__(self, conteudo: bytes, status=200, cortar_em=None):
        self.conteudo = conteudo
        self.status_code = status
        self.headers = {"content-length": str(len(conteudo))}
        self.cortar_em = cortar_em

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def iter_content(self, chunk_size=8192):
        dados = self.conteudo if self.cortar_em is None else self.conteudo[: self.cortar_em]
        for i in range(0, len(dados), chunk_size):
            yield dados[i:i + chunk_size]
        if self.cortar_em is not None:
            raise requests.exceptions.ChunkedEncodingError("conexão cortada")


class TestDownload:
    @patch("src.ingestao.requests.get")
    def test_salva_arquivo_completo(self, mock_get, tmp_path):
        mock_get.return_value = RespostaFalsa(b"a" * 100)
        destino = tmp_path / "ca-2020-02.csv"
        ingestao.download_csv("http://x/ca.csv", destino)
        assert destino.read_bytes() == b"a" * 100
        assert not (tmp_path / "ca-2020-02.csv.part").exists()

    @patch("src.ingestao.time.sleep")
    @patch("src.ingestao.requests.get")
    def test_continua_de_onde_parou_quando_a_conexao_cai(self, mock_get, _, tmp_path):
        conteudo = bytes(range(256)) * 4
        chamadas = []

        def falso(url, **kwargs):
            chamadas.append(kwargs["headers"].get("Range"))
            if len(chamadas) == 1:
                return RespostaFalsa(conteudo, cortar_em=300)
            inicio = int(kwargs["headers"]["Range"].split("=")[1].rstrip("-"))
            return RespostaFalsa(conteudo[inicio:], status=206)

        mock_get.side_effect = falso
        destino = tmp_path / "a.csv"
        ingestao.download_csv("http://x/a.csv", destino)
        assert destino.read_bytes() == conteudo
        assert chamadas == [None, "bytes=300-"]

    @patch("src.ingestao.time.sleep")
    @patch("src.ingestao.requests.get")
    def test_recomeca_se_o_servidor_ignora_o_range(self, mock_get, _, tmp_path):
        conteudo = b"abcdefghij" * 50
        respostas = iter([RespostaFalsa(conteudo, cortar_em=120), RespostaFalsa(conteudo)])
        mock_get.side_effect = lambda url, **kw: next(respostas)
        destino = tmp_path / "a.csv"
        ingestao.download_csv("http://x/a.csv", destino)
        assert destino.read_bytes() == conteudo

    @patch("src.ingestao.time.sleep")
    @patch("src.ingestao.requests.get")
    def test_desiste_depois_das_tentativas_e_nao_deixa_arquivo(self, mock_get, _, tmp_path):
        mock_get.side_effect = lambda url, **kw: RespostaFalsa(b"a" * 100, cortar_em=40)
        destino = tmp_path / "a.csv"
        with pytest.raises(IOError):
            ingestao.download_csv("http://x/a.csv", destino)
        assert not destino.exists()
        assert not (tmp_path / "a.csv.part").exists()

    @patch("src.ingestao.tamanho_remoto", return_value=100)
    def test_arquivo_cortado_e_considerado_incompleto(self, _, tmp_path):
        arquivo = tmp_path / "a.csv"
        arquivo.write_bytes(b"a" * 40)
        assert not ingestao.arquivo_completo(arquivo, "http://x/a.csv")
        arquivo.write_bytes(b"a" * 100)
        assert ingestao.arquivo_completo(arquivo, "http://x/a.csv")

    @patch("src.ingestao.tamanho_remoto", return_value=None)
    def test_sem_tamanho_no_servidor_mantem_o_arquivo(self, _, tmp_path):
        arquivo = tmp_path / "a.csv"
        arquivo.write_bytes(b"a")
        assert ingestao.arquivo_completo(arquivo, "http://x/a.csv")

    def test_arquivo_inexistente_nao_esta_completo(self, tmp_path):
        assert not ingestao.arquivo_completo(tmp_path / "nao.csv", "http://x/a.csv")

    @patch("src.ingestao.download_csv")
    @patch("src.ingestao.arquivo_completo")
    @patch("src.ingestao.filtrar_links_csv")
    @patch("src.ingestao.descobrir_links_csv")
    def test_baixa_so_o_que_falta(self, mock_links, mock_filtra, mock_completo, mock_baixa, tmp_path):
        links = [
            {"url": "http://x/1.csv", "nome": "Preços 1º semestre 2019", "semestre": "2019"},
            {"url": "http://x/2.csv", "nome": "Preços 2º semestre 2019", "semestre": "2019"},
        ]
        mock_links.return_value = links
        mock_filtra.return_value = (links, [])
        mock_completo.side_effect = [True, False]
        mock_baixa.side_effect = lambda url, destino: destino
        ingestao.download_todos_csvs(tmp_path)
        assert mock_baixa.call_count == 1
        assert mock_baixa.call_args[0][0] == "http://x/2.csv"


class TestTamanhoRemoto:
    @patch("src.ingestao.requests.get")
    def test_le_o_total_no_content_range(self, mock_get):
        resposta = RespostaFalsa(b"a", status=206)
        resposta.headers["content-range"] = "bytes 0-0/8176445"
        mock_get.return_value = resposta
        assert ingestao.tamanho_remoto("http://x/ca.zip") == 8176445
        assert mock_get.call_args.kwargs["headers"]["Range"] == "bytes=0-0"

    @patch("src.ingestao.requests.get")
    def test_total_desconhecido_vira_none(self, mock_get):
        resposta = RespostaFalsa(b"a", status=206)
        resposta.headers["content-range"] = "bytes 0-0/*"
        mock_get.return_value = resposta
        assert ingestao.tamanho_remoto("http://x/ca.zip") is None


PAGINA_ANP = """
<a href="https://anp/shpc/dsas/glp/glp-2020-02.csv">2º semestre de 2020</a>
<a href="https://anp/shpc/dsas/ca/ca-2020-02.csv">2º semestre de 2020</a>
<a href="https://anp/shpc/dsas/ca/ca-2021-02.csv">2º semestre de 2021</a>
<a href="https://anp/shpc/dsas/ca/precos-semestrais-ca.zip">1º semestre de 2022</a>
<a href="https://anp/shpc/dsas/ca/ca-2023-02.zip">2° semestre de 2023</a>
<a href="https://anp/shpc/dsas/glp/glp-2021-02.csv">2º semestre de 2021</a>
<a href="https://anp/shpc/dsas/glp/glp-2022-01.csv">1º semestre de 2022</a>
<a href="https://anp/shpc/dsas/glp/glp-2023-02.csv">2º semestre de 2023</a>
<a href="https://anp/shpc/dsan/2023/precos-glp-01.csv">Janeiro de 2023</a>
"""


class TestLinks:
    @patch("src.ingestao.requests.get")
    def test_escolhe_o_automotivo_e_nao_o_glp(self, mock_get):
        mock_get.return_value = MagicMock(text=PAGINA_ANP)
        selecionados, ignorados = ingestao.filtrar_links_csv(ingestao.descobrir_links_csv())
        assert [link["url"].split("/")[-1] for link in selecionados] == [
            "ca-2020-02.csv", "ca-2021-02.csv", "precos-semestrais-ca.zip", "ca-2023-02.zip",
        ]
        assert selecionados[3]["nome"] == "2º semestre de 2023"
        assert len(ignorados) == 5


class TestCobertura:
    def test_serie_completa(self):
        df = pd.DataFrame({"ano": [2020, 2020, 2020], "mes": [1, 2, 3]})
        assert meses_faltando(df) == []

    def test_acha_meses_faltando_entre_anos(self):
        df = pd.DataFrame({"ano": [2020, 2020, 2021], "mes": [11, 12, 3]})
        assert meses_faltando(df) == [(2021, 1), (2021, 2)]

    def test_agrupa_lacunas(self):
        faltando = [(2014, 3), (2014, 4), (2014, 5), (2014, 6), (2014, 8), (2015, 1)]
        assert resumir_lacunas(faltando) == ["2014-03 a 2014-06", "2014-08", "2015-01"]
