import re
import time
import unicodedata
from pathlib import Path
from typing import Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from src.utils import (
    DATA_RAW,
    AWS_ACCESS_KEY,
    AWS_SECRET_KEY,
    AWS_REGION,
    S3_BUCKET,
    setup_logger,
)

logger = setup_logger("ingestao")

ANP_BASE_URL = (
    "https://www.gov.br/anp/pt-br/centrais-de-conteudo/"
    "dados-abertos/serie-historica-de-precos-de-combustiveis"
)

PASTA_AUTOMOTIVOS = "/dsas/ca/"
CABECALHOS = {"User-Agent": "Mozilla/5.0 (combustivel-brasil-analytics)"}


def descobrir_links_csv(url: str = ANP_BASE_URL) -> list:
    logger.info("Buscando links de CSV na página da ANP...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "lxml")
    links = []

    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        # a partir de 2022 a ANP publica os combustíveis automotivos em ZIP
        if "csv" in href.lower() or href.lower().endswith(".zip"):
            nome = a_tag.get_text(strip=True) or href.split("/")[-1]
            nome = nome.replace("°", "º")
            semestre_match = re.search(r"(\d{4})", nome) or re.search(
                r"(\d{4})", href
            )
            semestre = semestre_match.group(1) if semestre_match else "desconhecido"
            links.append({"url": href, "nome": nome, "semestre": semestre})

    logger.info(f"Encontrados {len(links)} arquivos CSV")
    return links


def _normalizar_texto(texto: str) -> str:
    if not texto:
        return ""
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower()


def filtrar_links_csv(
    links: list,
    ano_min: int = 2004,
    ano_max: int = 2025,
    apenas_semestrais: bool = True,
) -> tuple[list, list]:
    selecionados = []
    ignorados = []
    vistos = set()
    for link in links:
        nome = link.get("nome", "")
        href = link.get("url", "")
        txt = _normalizar_texto(f"{nome} {href}")
        nome_norm = _normalizar_texto(nome)

        ano_match = re.search(r"(20\d{2})", txt)
        ano = int(ano_match.group(1)) if ano_match else None
        eh_semestre = "semestre" in txt

        if apenas_semestrais and not eh_semestre:
            ignorados.append(link)
            continue
        # o link do GLP tem o mesmo texto do link dos automotivos
        if apenas_semestrais and PASTA_AUTOMOTIVOS not in href:
            ignorados.append(link)
            continue
        if ano is None or ano < ano_min or ano > ano_max:
            ignorados.append(link)
            continue
        if nome_norm in vistos:
            ignorados.append(link)
            continue
        vistos.add(nome_norm)
        selecionados.append(link)

    return selecionados, ignorados


def tamanho_remoto(url: str) -> Optional[int]:
    """Tamanho do arquivo no servidor, ou None se o servidor não informar."""
    # a ANP recusa HEAD (403), então pede só o primeiro byte e lê o total no Content-Range
    try:
        with requests.get(
            url, stream=True, timeout=30, headers={**CABECALHOS, "Range": "bytes=0-0"}
        ) as resposta:
            resposta.raise_for_status()
            if resposta.status_code == 206:
                total = int(resposta.headers.get("content-range", "").rpartition("/")[2])
            else:
                total = int(resposta.headers.get("content-length", 0))
        return total or None
    except (requests.exceptions.RequestException, ValueError):
        return None


def arquivo_completo(destino: Path, url: str) -> bool:
    """True se o arquivo local existe e tem o mesmo tamanho do servidor.

    Se o servidor não informar o tamanho, considera completo (não dá para saber).
    """
    if not destino.exists():
        return False
    remoto = tamanho_remoto(url)
    if remoto is None:
        return True
    return destino.stat().st_size == remoto


TENTATIVAS_DOWNLOAD = 6
ESPERA_ENTRE_TENTATIVAS = 5  # segundos, multiplicado pelo número da tentativa


def _baixar_uma_vez(url: str, parcial: Path, chunk_size: int) -> Optional[int]:
    """Baixa (ou continua) o arquivo parcial. Devolve o tamanho total informado, se houver."""
    ja_baixado = parcial.stat().st_size if parcial.exists() else 0
    cabecalhos = dict(CABECALHOS)
    if ja_baixado:
        cabecalhos["Range"] = f"bytes={ja_baixado}-"

    with requests.get(url, stream=True, timeout=(30, 120), headers=cabecalhos) as resposta:
        resposta.raise_for_status()
        if ja_baixado and resposta.status_code == 206:
            modo = "ab"
            total = ja_baixado + int(resposta.headers.get("content-length", 0)) or None
        else:
            modo = "wb"
            ja_baixado = 0
            total = int(resposta.headers.get("content-length", 0)) or None

        with open(parcial, modo) as f:
            with tqdm(total=total, initial=ja_baixado, unit="B", unit_scale=True, desc=parcial.name) as pbar:
                for chunk in resposta.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    pbar.update(len(chunk))
    return total


def download_csv(url: str, destino: Path, chunk_size: int = 8192) -> Path:
    """Baixa o arquivo para um .part, continua de onde parou se a conexão cair
    e só renomeia quando o tamanho bate com o do servidor."""
    logger.info(f"Baixando: {url}")
    parcial = destino.with_name(destino.name + ".part")
    ultimo_erro = None

    for tentativa in range(1, TENTATIVAS_DOWNLOAD + 1):
        try:
            total = _baixar_uma_vez(url, parcial, chunk_size)
            tamanho = parcial.stat().st_size
            if total and tamanho != total:
                raise IOError(f"Download incompleto de {destino.name}: {tamanho} de {total} bytes")
            parcial.replace(destino)
            logger.info(f"Salvo em: {destino}")
            return destino
        except (requests.exceptions.RequestException, IOError) as erro:
            ultimo_erro = erro
            logger.warning(
                f"Tentativa {tentativa}/{TENTATIVAS_DOWNLOAD} falhou para {destino.name}: {erro}"
            )
            if tentativa < TENTATIVAS_DOWNLOAD:
                time.sleep(ESPERA_ENTRE_TENTATIVAS * tentativa)

    if parcial.exists():
        parcial.unlink()
    raise IOError(f"Não consegui baixar {destino.name}: {ultimo_erro}")


def download_todos_csvs(
    destino_dir: Path = DATA_RAW,
    ano_min: int = 2004,
    ano_max: int = 2025,
    apenas_semestrais: bool = True,
) -> list:
    destino_dir.mkdir(parents=True, exist_ok=True)
    links = descobrir_links_csv()
    links_total = len(links)
    ignorados = []

    if apenas_semestrais:
        links, ignorados = filtrar_links_csv(
            links,
            ano_min=ano_min,
            ano_max=ano_max,
            apenas_semestrais=True,
        )

    logger.info(
        f"Links encontrados: {links_total} | "
        f"considerados: {len(links)} | ignorados: {len(ignorados)}"
    )
    arquivos = []
    baixados = 0
    pulados = 0

    for link in links:
        nome_arquivo = re.sub(r"[^\w\-.]", "_", link["nome"])
        if not nome_arquivo.endswith(".csv"):
            nome_arquivo += ".csv"
        destino = destino_dir / nome_arquivo

        if arquivo_completo(destino, link["url"]):
            logger.info(f"Arquivo já existe e está completo, pulando: {destino.name}")
            arquivos.append(destino)
            pulados += 1
            continue
        if destino.exists():
            logger.warning(f"Arquivo incompleto, baixando de novo: {destino.name}")

        try:
            arquivo = download_csv(link["url"], destino)
            arquivos.append(arquivo)
            baixados += 1
        except (requests.exceptions.RequestException, IOError) as e:
            logger.error(f"Erro ao baixar {link['url']}: {e}")

    logger.info(
        f"Download concluído: {len(arquivos)} arquivos "
        f"(baixados={baixados}, pulados={pulados}, ignorados={len(ignorados)})"
    )
    return arquivos


def _criar_cliente_s3():
    if not AWS_ACCESS_KEY or not AWS_SECRET_KEY:
        raise ValueError(
            "Credenciais AWS não configuradas. Verifique o arquivo .env"
        )
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY,
        aws_secret_access_key=AWS_SECRET_KEY,
        region_name=AWS_REGION,
    )


def upload_para_s3(
    arquivo_local: Path,
    s3_key: Optional[str] = None,
    bucket: str = S3_BUCKET,
) -> str:
    s3 = _criar_cliente_s3()

    if s3_key is None:
        s3_key = f"raw/{arquivo_local.name}"

    logger.info(f"Enviando {arquivo_local.name} -> s3://{bucket}/{s3_key}")
    s3.upload_file(str(arquivo_local), bucket, s3_key)

    uri = f"s3://{bucket}/{s3_key}"
    logger.info(f"Upload concluído: {uri}")
    return uri


def upload_todos_para_s3(diretorio: Path = DATA_RAW) -> list:
    uris = []
    csvs = list(diretorio.glob("*.csv"))
    logger.info(f"Enviando {len(csvs)} arquivos para S3...")

    for csv_file in tqdm(csvs, desc="Upload S3"):
        try:
            uri = upload_para_s3(csv_file)
            uris.append(uri)
        except (ValueError, OSError, BotoCoreError, ClientError) as e:
            logger.error(f"Erro no upload de {csv_file.name}: {e}")

    return uris


def download_de_s3(
    s3_key: str,
    destino: Optional[Path] = None,
    bucket: str = S3_BUCKET,
) -> Path:
    s3 = _criar_cliente_s3()

    if destino is None:
        nome_arquivo = s3_key.split("/")[-1]
        destino = DATA_RAW / nome_arquivo

    destino.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Baixando s3://{bucket}/{s3_key} -> {destino}")
    s3.download_file(bucket, s3_key, str(destino))
    logger.info(f"Download concluído: {destino}")
    return destino
