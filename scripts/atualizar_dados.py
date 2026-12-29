"""Confere os CSVs da ANP, baixa só os que estão faltando ou incompletos,
refaz o ETL, mostra quais meses ainda faltam e roda o notebook 04.

    python scripts/atualizar_dados.py

Precisa de internet e acesso ao site da ANP. Para pular uma etapa:
    --sem-download    não acessa a ANP; usa os CSVs que já estão em data/raw
                      (útil se o site estiver bloqueando ou se você baixou
                      arquivos à mão pelo navegador)
    --sem-etl         só confere e baixa os arquivos
    --sem-notebook    não roda o notebook 04
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from src.cobertura import meses_faltando, resumir_lacunas
from src.ingestao import download_todos_csvs
from src.utils import DATA_EXTERNAL, DATA_PROCESSED, DATA_RAW, setup_logger

logger = setup_logger("atualizar_dados")
NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "04_modelagem_ml.ipynb"
MAX_DIAS_EXTERNOS = 30


def hoje() -> pd.Timestamp:
    return pd.Timestamp.now()


def precisa_atualizar(caminho: Path) -> bool:
    if not caminho.exists():
        return True
    # olha o último dia do arquivo: se o download veio sem o ano atual, tenta de novo
    ultimo = pd.read_parquet(caminho)["data"].max()
    return (hoje() - ultimo).days > MAX_DIAS_EXTERNOS


def baixar_externos() -> None:
    """IPCA (sempre atualizado), e dólar e Brent (EIA, com FRED de reserva) se faltarem ou se o último dia tiver mais de 30 dias."""
    from src.inflacao import salvar_ipca
    from src.scraping import salvar_dados_externos

    DATA_EXTERNAL.mkdir(parents=True, exist_ok=True)
    salvar_ipca()

    esperados = [DATA_EXTERNAL / "cotacao_dolar.parquet", DATA_EXTERNAL / "preco_brent.parquet"]
    if not any(precisa_atualizar(p) for p in esperados):
        logger.info("Dólar e Brent têm dados dos últimos 30 dias; pulando.")
        return
    logger.info("Baixando dólar e Brent...")
    salvar_dados_externos()


def conferir_cobertura() -> None:
    caminho = DATA_PROCESSED / "agg_mensal_nacional.parquet"
    if not caminho.exists():
        logger.warning("Série mensal ainda não existe; rode o ETL primeiro.")
        return
    df = pd.read_parquet(caminho)
    gasolina = df[df["produto_padronizado"] == "Gasolina Comum"]
    faltando = meses_faltando(gasolina)
    if not faltando:
        logger.info(f"Série da gasolina completa: {len(gasolina)} meses seguidos.")
        return
    logger.warning(
        f"Faltam {len(faltando)} meses na série da gasolina: "
        + "; ".join(resumir_lacunas(faltando))
    )
    logger.warning(
        "Se os arquivos já foram conferidos, esses meses não existem na ANP. "
        "O modelo ignora as linhas que dependem deles."
    )


def rodar_notebook() -> None:
    logger.info("Rodando o notebook 04 (leva alguns minutos)...")
    subprocess.run(
        [
            sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
            "--execute", "--inplace", "--ExecutePreprocessor.timeout=1800",
            str(NOTEBOOK),
        ],
        check=True,
    )
    print("\nNotebook 04 atualizado. As métricas novas estão nele; copie as de "
          "Random Forest e Gradient Boosting para a seção 'Resultados do ML' do README.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--sem-download", action="store_true")
    parser.add_argument("--sem-etl", action="store_true")
    parser.add_argument("--sem-notebook", action="store_true")
    args = parser.parse_args()

    if args.sem_download:
        arquivos = sorted(DATA_RAW.glob("*.csv"))
        logger.info(f"Sem download: usando {len(arquivos)} CSVs que já estão em {DATA_RAW}")
    else:
        arquivos = download_todos_csvs(DATA_RAW)
        logger.info(f"{len(arquivos)} arquivos da ANP conferidos em {DATA_RAW}")

    baixar_externos()

    if not args.sem_etl:
        from src.etl import executar_pipeline_etl
        executar_pipeline_etl(salvar_parquet=True, tamanho_lote=10)
    conferir_cobertura()

    if not args.sem_etl and not args.sem_notebook:
        rodar_notebook()


if __name__ == "__main__":
    main()
