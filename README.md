# ⛽ Combustível Brasil Analytics

Projeto de dados end-to-end com dados reais da ANP, cobrindo ingestão, ETL, análise exploratória, modelagem de Machine Learning e dashboard interativo.
O artefato processado atual consolida **20.484.968 registros** (2004–2025), e o `data/raw` atual contém **44 CSVs semestrais** (2004–2025).

> Projeto de portfólio desenvolvido por **Leonardo Henrique Ramos Ferreira**

---

## Funcionalidades

| Módulo | O que faz |
|--------|-----------|
| **Ingestão** | Scraping automático dos CSVs da ANP + cotação USD/BRL (BCB) + preço do Brent (EIA) |
| **ETL** | Limpeza e enriquecimento de ~20,5M registros (artefato processado atual) com batch processing + DuckDB para evitar OOM |
| **EDA** | Evolução histórica, sazonalidade, impacto de COVID / Guerra Ucrânia / política Petrobras |
| **ML** | Previsão de preços (Holt-Winters + Random Forest + Gradient Boosting + baselines) + clustering de municípios por KMeans + análise contrafactual de impacto de choques externos |
| **Correlação** | Correlação entre preço do combustível, câmbio USD/BRL e Brent |
| **Dashboard** | App Streamlit com 5 páginas, filtros dinâmicos e gráficos Plotly interativos |

---

## Tecnologias

- **Python 3.13** · pandas · DuckDB · PyArrow
- **Machine Learning:** scikit-learn (Random Forest, Gradient Boosting, KMeans) · statsmodels (Holt-Winters)
- **Dashboard:** Streamlit · Plotly
- **Testes:** pytest — 74 testes automatizados
- **Dados:** ANP · Banco Central do Brasil · EIA (U.S. Energy Information Administration)

---

## Estrutura do Projeto

```
Combustivel Brasil Analytics/
├── data/
│   ├── raw/              # CSVs originais da ANP (44 arquivos semestrais, 2004–2025)
│   ├── processed/        # Parquet limpo (~20,5M registros no artefato atual) + agregações
│   │   └── models/       # Modelos ML treinados (.joblib)
│   └── external/         # Cotação dólar + preço Brent
├── src/
│   ├── etl.py            # Pipeline ETL com batch processing
│   ├── ml.py             # Modelos de previsão e clustering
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
├── tests/                # 74 testes automatizados (ETL, ML, Scraping)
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
Para baixar tudo (ANP, dólar e Brent), refazer o ETL e rodar o notebook 04 de uma vez, use `python scripts/atualizar_dados.py`. Não precisa de chave nenhuma; o `.env` só é usado no envio para o S3.

### 4. Executar o ETL

> ⚠️ O ETL completo leva ~15-30 minutos e processa ~20,5 milhões de registros no artefato atual.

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
| 2004-2025 | Em `data/raw`, ha 44 CSVs semestrais da ANP. A série mensal da gasolina tinha 220 dos 260 meses possíveis (faltavam 40, na maioria de fevereiro a junho de alguns primeiros semestres e no fim de 2020); parte disso parece download cortado. `scripts/atualizar_dados.py` baixa de novo só os arquivos incompletos e lista os meses que continuarem faltando |
| 2004-2025 | Parquet principal (`data/processed/combustiveis_brasil.parquet`) com 20.484.968 registros |
| 2004-2026* | Em `data/external`, dolar e Brent podem avancar alem de 2025 conforme disponibilidade das fontes |

**Fonte:** [ANP - Agencia Nacional do Petroleo](https://www.gov.br/anp/pt-br/centrais-de-conteudo/dados-abertos/serie-historica-de-precos-de-combustiveis)

\* Esse periodo estendido se aplica apenas aos dados externos, nao aos CSVs da ANP nem ao parquet principal.

---

## Resultados do ML

- **Holt-Winters** prevê o preço em R$/litro. MAE de ~R$ 0,667/L na validação temporal (valor de uma execução anterior, ainda não reconferido). O R² pode ficar negativo por causa das quebras da série (COVID-19, guerra na Ucrânia), então o MAE é a métrica principal.
- **Random Forest e Gradient Boosting** preveem a variação % do mês. As features usam só meses anteriores: lags, médias móveis e variação de 3 meses calculadas a partir do mês anterior, mais componentes sazonais.

Validação com **TimeSeriesSplit** (5 janelas temporais).

Uma versão anterior calculava as médias móveis e a variação de 3 meses incluindo o preço do próprio mês que o modelo tentava prever. Isso inflava o R². O cálculo foi corrigido e há um teste que garante que as features não mudam quando o preço do mês muda.

Os lags e as médias móveis são calculados por data: se faltar um mês na série, as linhas que dependem dele são descartadas, em vez de usar um mês mais antigo no lugar.

Variação mensal de preço é difícil de prever. Resultado do notebook 04 com os dados reais da ANP (série de 211 meses, 199 usados na modelagem, validação temporal):

| Modelo | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest | 0,0144 | 0,0201 | -0,4289 |
| Gradient Boosting | 0,0167 | 0,0221 | -0,7979 |
| Naive (última variação) | 0,0130 | 0,0213 | -0,5331 |
| MM3m (variações) | 0,0140 | 0,0206 | -0,3623 |
| Regressão Linear | 0,0132 | 0,0186 | -0,3704 |

Nenhum modelo tem R² positivo, e o baseline ingênuo tem o menor MAE. Com essas features, a variação mensal do preço não é previsível. O valor do projeto está no pipeline e na checagem de vazamento, não na previsão.

Falta um mês na série da gasolina: 2020-09. Os arquivos de 2005 e 2014 da ANP vêm zipados com extensão .csv, e o ETL lê o CSV de dentro do ZIP.

---|---|---|---|
| Random Forest | 0,0158 | 0,0219 | -0,3238 |
| Gradient Boosting | 0,0165 | 0,0223 | -0,4188 |
| Naive (última variação) | 0,0140 | 0,0228 | -0,5091 |
| MM3m (variações) | 0,0152 | 0,0222 | -0,3553 |
| Regressão Linear | 0,0169 | 0,0241 | -0,7604 |

Nenhum modelo tem R² positivo. O Random Forest e o Gradient Boosting não ganham do baseline ingênuo no MAE, então com essas features a variação mensal do preço não é previsível. O resultado é esse mesmo, e o valor do projeto está no pipeline e na checagem de vazamento, não na previsão.

A série tem 13 meses faltando (2005-01 a 2005-06, 2014-01 a 2014-06 e 2020-09). Os arquivos do 1º semestre de 2005 e de 2014 foram baixados, mas o ETL não conseguiu ler.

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
