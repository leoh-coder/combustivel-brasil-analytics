# ⛽ Combustível Brasil Analytics

Projeto de dados end-to-end com dados reais da ANP, cobrindo ingestão, ETL, análise exploratória, modelagem de Machine Learning e dashboard interativo.
O artefato processado atual consolida **25.032.687 registros** (2004–2025), e o `data/raw` atual contém **44 CSVs semestrais** (2004–2025).

> Projeto de portfólio desenvolvido por **Leonardo Henrique Ramos Ferreira**

---

## Funcionalidades

| Módulo | O que faz |
|--------|-----------|
| **Ingestão** | Scraping automático dos CSVs da ANP + cotação USD/BRL e IPCA (BCB) + preço do Brent (EIA) |
| **ETL** | Limpeza e enriquecimento de ~25M registros (artefato processado atual) com batch processing + DuckDB para evitar OOM |
| **EDA** | Evolução histórica, sazonalidade, impacto de COVID / Guerra Ucrânia / política Petrobras |
| **ML** | Projeção de até 6 meses com faixas de 80% e 95%, preço real (IPCA), backtest com origem móvel, comparação entre Holt-Winters, Random Forest, Gradient Boosting e baselines + clustering de municípios por KMeans + análise contrafactual de impacto de choques externos |
| **Correlação** | Correlação entre preço da gasolina comum, câmbio USD/BRL e Brent |
| **Dashboard** | App Streamlit com 5 páginas, filtros dinâmicos e gráficos Plotly interativos |

---

## Tecnologias

- **Python 3.13** · pandas · DuckDB · PyArrow
- **Machine Learning:** scikit-learn (Random Forest, Gradient Boosting, KMeans) · statsmodels (Holt-Winters)
- **Dashboard:** Streamlit · Plotly
- **Testes:** pytest — 132 testes automatizados
- **Dados:** ANP · Banco Central do Brasil · EIA (U.S. Energy Information Administration)

---

## Estrutura do Projeto

```
Combustivel Brasil Analytics/
├── data/
│   ├── raw/              # CSVs originais da ANP (44 arquivos semestrais, 2004–2025)
│   ├── processed/        # Parquet limpo (~25M registros no artefato atual) + agregações
│   │   └── models/       # Modelos ML treinados (.joblib)
│   └── external/         # Cotação do dólar, preço do Brent e IPCA
├── src/
│   ├── etl.py            # Pipeline ETL com batch processing
│   ├── ml.py             # Modelos de previsão, projeção com faixa e clustering
│   ├── backtest.py       # Backtest com origem móvel
│   ├── inflacao.py       # IPCA e preço real
│   ├── eda.py            # Funções de visualização
│   ├── scraping.py       # Coleta de dados externos
│   ├── ingestao.py       # Download dos CSVs da ANP
│   └── utils.py          # Configurações e utilitários
├── dashboard/
│   ├── app.py            # Entrada do Streamlit (st.navigation)
│   ├── pages/            # 5 páginas do dashboard
│   └── components/       # Gráficos e filtros reutilizáveis
├── notebooks/
│   ├── 01_ingestao.ipynb
│   ├── 02_etl_limpeza.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_modelagem_ml.ipynb
│   └── 05_correlacao.ipynb
├── tests/                # 132 testes automatizados (ETL, ML, backtest, inflação, download)
└── requirements.txt      # Dependências com versões fixas
```

---

## Como Rodar

### 1. Clonar e instalar

```bash
git clone https://github.com/leoh-coder/combustivel-brasil-analytics.git
cd combustivel-brasil-analytics
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# ou: .venv\Scripts\activate  (Windows)
pip install -r requirements.txt
```

### 2. Variáveis de ambiente (opcional — só para upload S3)

```bash
cp .env.example .env
# Preencher: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, S3_BUCKET_NAME
```

### 3. Baixar os dados da ANP

```bash
python scripts/download_anp.py
```

O download confere o tamanho de cada arquivo e baixa de novo os que estiverem incompletos.
Para baixar tudo (ANP, dólar, Brent e IPCA), refazer o ETL e rodar o notebook 04 de uma vez, use `python scripts/atualizar_dados.py`. Dólar e Brent só são baixados de novo quando o último dia do arquivo tem mais de 30 dias. Não precisa de chave nenhuma; o `.env` só é usado no envio para o S3.

### 4. Executar o ETL

> ⚠️ O ETL completo leva ~15-30 minutos e processa ~25 milhões de registros no artefato atual.

```bash
python -c "
from src.etl import executar_pipeline_etl
executar_pipeline_etl(salvar_parquet=True, tamanho_lote=10)
"
```

### 5. Rodar o dashboard

```bash
python -m streamlit run dashboard/app.py
```

Acesse: **http://localhost:8501**

### 6. Rodar os notebooks (opcional)

```bash
jupyter notebook
# Execute na ordem: 01 → 02 → 03 → 04 → 05
# Se o ETL já rodou, pode começar direto do 03
```

### 7. Rodar os testes

```bash
pytest tests/ -v
```

---

## Sobre os Dados

| Periodo | Situacao |
|---------|----------|
| 2004-2025 | Em `data/raw`, 44 CSVs semestrais de combustíveis automotivos da ANP. A série mensal da gasolina vai de 2004-05 a 2025-12 e tem 259 dos 260 meses. Falta 2020-09: o arquivo da ANP não tem nenhuma coleta entre 18/08/2020 e 18/10/2020 |
| 2004-2025 | Parquet principal (`data/processed/combustiveis_brasil.parquet`) com 25.032.687 registros |
| 2004-2026* | Em `data/external`, dolar, Brent e IPCA podem avancar alem de 2025 conforme disponibilidade das fontes |

**Fonte:** [ANP - Agencia Nacional do Petroleo](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis)

\* Esse periodo estendido se aplica apenas aos dados externos, nao aos CSVs da ANP nem ao parquet principal.

---

## Resultados do ML

Todos os números abaixo são da gasolina comum, com a série completa até 2025-12.

### Projeção de curto prazo

A página de previsão mostra uma projeção de até 6 meses com faixas de 80% e 95%. É uma projeção com margem de erro, não uma certeza: usa só o histórico de preços e não enxerga política, guerra nem decisões da Petrobras.

O modelo é um ETS com tendência amortecida, ajustado no log do preço. Testei nos últimos 36 meses (2023 a 2025) com origem móvel: para cada mês, o modelo só vê os preços até 1, 3 ou 6 meses antes. MAE em R$/litro, preço nominal:

| Horizonte | Projeção (ETS) | Holt-Winters | Repetir o último preço | Mesmo mês do ano anterior |
|---|---|---|---|---|
| 1 mês | 0,0753 | 0,1319 | 0,0680 | 0,6266 |
| 3 meses | 0,2061 | 0,3365 | 0,1589 | 0,6266 |
| 6 meses | 0,3426 | 0,5799 | 0,2717 | 0,6266 |

A projeção erra menos que o Holt-Winters, mas repetir o último preço errou menos que ela nos três horizontes. A linha central não deve ser lida como melhor do que "o preço fica onde está". O que ela acrescenta é a faixa.

Fração dos preços observados que caiu dentro de cada faixa:

| Horizonte | Faixa de 80% | Faixa de 95% |
|---|---|---|
| 1 mês | 86,1% | 97,2% |
| 3 meses | 88,9% | 94,4% |
| 6 meses | 91,7% | 91,7% |

A faixa de 80% ficou mais larga do que precisava nesse período. São só 36 meses, e os testes de 3 e 6 meses se sobrepõem, então a cobertura é uma estimativa grosseira. Para refazer a conta: `python scripts/rodar_backtest.py`.

### Preço real

O preço real desconta a inflação: cada mês é corrigido pelo IPCA (série 433 do Banco Central) para reais do último mês disponível do índice. Serve para comparar anos diferentes sem confundir alta do combustível com inflação geral. Na página de previsão dá para escolher entre preço nominal e real. Com o preço real, a conclusão do backtest é a mesma (MAE de 0,0793 da projeção contra 0,0750 de repetir o último preço, em 1 mês).

### Variação mensal

Random Forest e Gradient Boosting preveem a variação do mês usando só meses anteriores: lags, médias móveis e variação de 3 meses, mais componentes sazonais. Resultado do notebook 04 (série de 259 meses, 247 usados), com **TimeSeriesSplit** de 5 janelas:

| Modelo | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 0,0258 | 0,0329 | -1,7465 |
| Gradient Boosting | 0,0338 | 0,0402 | -3,6538 |
| Naive (última variação) | 0,0158 | 0,0259 | -0,3928 |
| MM3m (variações) | 0,0170 | 0,0259 | -0,3101 |
| Regressão Linear | 0,0153 | 0,0238 | -0,2200 |

Nenhum modelo tem R² positivo. O Random Forest e o Gradient Boosting perdem do baseline ingênuo, e a regressão linear fica quase igual a ele. Com essas features, não consegui prever a variação mensal do preço.

Esses modelos não usam dólar nem Brent. Testei dólar e Brent como variáveis e não melhorou a previsão: com a variação dos dois nos 3 meses anteriores, prevendo a variação do preço real, o melhor modelo (regressão linear) teve MAE de 0,0157, contra 0,0136 de supor que o preço não muda. Por isso eles ficaram fora do dashboard.

Para refazer o experimento, com o ETL rodado e os dados externos baixados: `python scripts/experimento_dolar_brent.py`. Em setembro de 2026 a EIA retirou dias antigos da série do Brent. Recuperei esses dias da versão guardada no ALFRED (FRED) para a minha cópia; com o arquivo que a EIA publica hoje, o MAE da regressão linear sai 0,0156.

O Holt-Winters, na validação da página (5 janelas de 12 meses), tem MAE de R$ 0,6591/L.

### Correções

- Uma versão anterior calculava as médias móveis e a variação de 3 meses incluindo o preço do próprio mês que o modelo tentava prever, o que inflava o R². Há um teste que garante que as features não mudam quando o preço do mês muda.
- Os lags e as médias móveis são calculados por data: se faltar um mês, as linhas que dependem dele são descartadas.
- A partir de 2022 a ANP publica os combustíveis automotivos em ZIP, e o download estava pegando os arquivos de gás de cozinha no lugar deles. O ETL descartava tudo e a série parava em 2021. As métricas publicadas antes disso eram dessa série cortada.

---

## Screenshots do Dashboard

As capturas abaixo mostram as principais páginas do dashboard Streamlit.

### Visão Geral Nacional

![Visão Geral Nacional](docs/screenshots/01_visao_geral.png)

### Comparativo por Estado

![Comparativo por Estado](docs/screenshots/02_comparativo.png)

### Presidente Prudente

![Presidente Prudente](docs/screenshots/03_presidente_prudente.png)

### Previsão de Preço

![Previsão de Preço](docs/screenshots/04_previsao.png)

### Comparativo de Cidades

![Comparativo de Cidades](docs/screenshots/05_cidades.png)
---

## Autor

**Leonardo Henrique Ramos Ferreira**
[GitHub](https://github.com/leoh-coder) · [LinkedIn](https://linkedin.com/in/leonardo-henrique-ramos-ferreira-43aa632ba)
