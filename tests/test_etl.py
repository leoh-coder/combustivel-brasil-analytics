from pathlib import Path
import shutil
from uuid import uuid4

import pandas as pd

import src.etl as etl
from dashboard.components.charts import grafico_estados_ranking
from src.etl import normalizar_texto, padronizar_colunas, limpar_dados


class TestNormalizarTexto:
    def test_remove_acentos(self):
        assert normalizar_texto("São Paulo") == "SAO PAULO"
        assert normalizar_texto("Paraná") == "PARANA"
        assert normalizar_texto("Ceará") == "CEARA"

    def test_uppercase(self):
        assert normalizar_texto("gasolina comum") == "GASOLINA COMUM"

    def test_strip(self):
        assert normalizar_texto("  São Paulo  ") == "SAO PAULO"

    def test_non_string(self):
        assert normalizar_texto(123) == 123
        assert normalizar_texto(None) is None


class TestPadronizarColunas:
    def test_renomeia_colunas(self):
        df = pd.DataFrame({
            "Região - Sigla": ["SE"],
            "Estado - Sigla": ["SP"],
            "Município": ["SAO PAULO"],
        })
        resultado = padronizar_colunas(df)
        assert all(col == col.lower() for col in resultado.columns)
        assert all(" " not in col for col in resultado.columns)

    def test_padronizar_colunas_sem_colisao(self):
        df = pd.DataFrame({
            "Estado": ["São Paulo"],
            "Estado - Sigla": ["SP"],
            "Município": ["São Paulo"],
        })
        resultado = padronizar_colunas(df)
        assert len(resultado.columns) == len(set(resultado.columns))


class TestLimparDados:
    def test_converte_datas(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert pd.api.types.is_datetime64_any_dtype(df["data_coleta"])

    def test_converte_valores(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert pd.api.types.is_numeric_dtype(df["valor_venda"])

    def test_remove_valores_absurdos(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert (df["valor_venda"] < 50).all()
        assert (df["valor_venda"] > 0).all()

    def test_remove_nulos(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert df["data_coleta"].notna().all()
        assert df["valor_venda"].notna().all()

    def test_padroniza_produto(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert "produto_padronizado" in df.columns

    def test_cria_ano_mes(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert "ano" in df.columns
        assert "mes" in df.columns

    def test_estado_sigla(self, df_etl_base):
        df = limpar_dados(df_etl_base)
        assert "estado_sigla" in df.columns
        assert "SP" in df["estado_sigla"].values

    def test_dataframe_vazio(self):
        df_vazio = pd.DataFrame(
            columns=["data_coleta", "valor_venda", "produto", "estado", "municipio", "bandeira"]
        )
        resultado = limpar_dados(df_vazio)
        assert resultado.empty

    def test_todos_valores_nulos(self, df_etl_base):
        df = df_etl_base.copy()
        df["valor_venda"] = None
        resultado = limpar_dados(df)
        assert resultado.empty

    def test_produto_desconhecido(self, df_etl_base):
        df = df_etl_base.copy()
        df["produto"] = "QUEROSENE AVIACAO"
        resultado = limpar_dados(df)
        assert "produto_padronizado" in resultado.columns
        assert (resultado["produto_padronizado"] == "QUEROSENE AVIACAO").all()

    def test_deduplicacao_sem_produto_nao_quebra(self):
        df = pd.DataFrame({
            "data_coleta": ["01/01/2024", "01/01/2024"],
            "valor_venda": ["5,10", "5,10"],
            "cnpj": ["12345678000190", "12345678000190"],
            "estado": ["SAO PAULO", "SAO PAULO"],
            "municipio": ["PRESIDENTE PRUDENTE", "PRESIDENTE PRUDENTE"],
            "bandeira": ["BRANCA", "BRANCA"],
        })
        resultado = limpar_dados(df)
        assert len(resultado) == 1


class TestPipelineDeduplicacaoGlobal:
    def test_remove_duplicatas_entre_lotes_no_consolidado(self, monkeypatch):
        base = Path(f"etl_dedup_test_{uuid4().hex}")
        try:
            raw_dir = base / "raw"
            processed_dir = base / "processed"
            external_dir = base / "external"
            raw_dir.mkdir(parents=True)
            processed_dir.mkdir(parents=True)
            external_dir.mkdir(parents=True)

            csv_content = (
                "Data da Coleta;CNPJ da Revenda;Produto;Valor de Venda\n"
                "01/01/2025;12345678000190;GASOLINA COMUM;5,10\n"
            )
            (raw_dir / "lote_a.csv").write_text(csv_content, encoding="utf-8")
            (raw_dir / "lote_b.csv").write_text(csv_content, encoding="utf-8")

            monkeypatch.setattr(etl, "DATA_RAW", Path(raw_dir))
            monkeypatch.setattr(etl, "DATA_PROCESSED", Path(processed_dir))
            monkeypatch.setattr(etl, "DATA_EXTERNAL", Path(external_dir))

            etl.executar_pipeline_etl(salvar_parquet=False, tamanho_lote=1)

            saida = pd.read_parquet(processed_dir / "combustiveis_brasil.parquet")
            chave = [
                col for col in ["data_coleta", "cnpj", "produto_padronizado"]
                if col in saida.columns
            ]
            duplicatas = saida.duplicated(subset=chave).sum() if chave else 0

            assert len(saida) == 1
            assert duplicatas == 0
        finally:
            shutil.rmtree(base, ignore_errors=True)


class TestLerCsvZipado:
    """Arquivos de 2005 e 2014 da ANP vêm como ZIP com extensão .csv."""

    CONTEUDO = "Produto;Preco\nGASOLINA;5,50\nETANOL;3,90\n"

    def test_le_csv_normal(self, tmp_path):
        from src.etl import _ler_csv
        arq = tmp_path / "normal.csv"
        arq.write_text(self.CONTEUDO, encoding="utf-8")
        assert len(_ler_csv(arq)) == 2

    def test_le_zip_com_extensao_csv(self, tmp_path):
        import zipfile
        from src.etl import _ler_csv
        arq = tmp_path / "antigo.csv"
        with zipfile.ZipFile(arq, "w") as z:
            z.writestr("interno.csv", self.CONTEUDO.encode("latin-1"))
        df = _ler_csv(arq)
        assert list(df.columns) == ["Produto", "Preco"]
        assert len(df) == 2

    def test_zip_sem_csv_retorna_none(self, tmp_path):
        import zipfile
        from src.etl import _ler_csv
        arq = tmp_path / "vazio.csv"
        with zipfile.ZipFile(arq, "w") as z:
            z.writestr("leia-me.txt", "nada")
        assert _ler_csv(arq) is None


class TestBom:
    """Quase todos os CSVs da ANP começam com BOM (marca de codificação)."""

    CONTEUDO = (
        "Regiao - Sigla;Estado - Sigla;Municipio;CNPJ da Revenda;Produto;Data da Coleta;Valor de Venda;Bandeira\n"
        "SE;SP;SÃO PAULO;1;GASOLINA;01/01/2024;5,50;IPIRANGA\n"
        "N;AC;RIO BRANCO;2;ETANOL;02/01/2024;3,90;BRANCA\n"
    )

    def _rodar_etl(self, base, encoding, monkeypatch):
        for nome in ("raw", "processed", "external"):
            (base / nome).mkdir(parents=True)
            monkeypatch.setattr(etl, f"DATA_{nome.upper()}", base / nome)
        (base / "raw" / "a.csv").write_text(self.CONTEUDO, encoding=encoding)
        etl.executar_pipeline_etl(salvar_parquet=False)
        saida = pd.read_parquet(base / "processed" / "combustiveis_brasil.parquet")
        return saida.sort_values("cnpj", ignore_index=True)

    def test_primeira_coluna_sem_a_marca(self, tmp_path):
        arq = tmp_path / "bom.csv"
        arq.write_text(self.CONTEUDO, encoding="utf-8-sig")
        assert arq.read_bytes().startswith(b"\xef\xbb\xbf")
        assert etl._ler_csv(arq).columns[0] == "Regiao - Sigla"

    def test_etl_igual_com_e_sem_bom(self, tmp_path, monkeypatch):
        com = self._rodar_etl(tmp_path / "com", "utf-8-sig", monkeypatch)
        sem = self._rodar_etl(tmp_path / "sem", "utf-8", monkeypatch)
        assert com["regiao"].tolist() == ["SE", "N"]
        pd.testing.assert_frame_equal(com, sem)


def test_ranking_de_estados_igual_ao_do_dashboard(tmp_path):
    # AC tem 3 coletas no mês barato e 1 no caro: a média dos meses é 5, a dos registros é 4
    df = pd.DataFrame({
        "ano": 2024,
        "mes": [1, 2, 1, 1, 1, 2, 1],
        "estado_sigla": ["SP"] * 2 + ["AC"] * 5,
        "municipio": "X",
        "bandeira": "BRANCA",
        "produto_padronizado": ["Gasolina Comum"] * 6 + ["Etanol"],
        "valor_venda": [4.0, 5.0, 3.0, 3.0, 3.0, 7.0, 1.0],
    })
    caminho = tmp_path / "dados.parquet"
    df.to_parquet(caminho)
    ranking = etl.executar_queries_duckdb(caminho)["top_estados_gasolina"]
    ranking = ranking.set_index("estado_sigla")
    assert list(ranking.index) == ["AC", "SP"]
    assert ranking["preco_medio"].to_dict() == {"AC": 5.0, "SP": 4.5}
    assert ranking["n_registros"].to_dict() == {"AC": 4, "SP": 2}

    mensal = etl.criar_aggregacoes(df)["mensal_estado_produto"]
    barras = grafico_estados_ranking(mensal, "Gasolina Comum").data[0]
    assert dict(zip(barras.y, barras.x)) == {"AC": 5.0, "SP": 4.5}
