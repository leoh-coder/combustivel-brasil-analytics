from pathlib import Path
from io import StringIO

import joblib
import pandas as pd
import streamlit as st

from dashboard.components.charts import card_metrica, grafico_previsao
from dashboard.components.filters import filtro_combustivel
from src.eda import plot_contrafactual, plot_holt_winters_vs_real, plot_previsto_vs_real
from src.inflacao import CAMINHO_IPCA, calcular_preco_real
from src.ml import (
    MAX_MESES_PROJECAO,
    analise_contrafactual_holt_winters,
    comparar_modelos,
    preparar_features_temporais,
    prever_holt_winters,
    prever_proximo_periodo,
    projetar_com_faixa,
    treinar_holt_winters,
    treinar_modelo_previsao,
)
from src.utils import construir_coluna_data


st.header("🔮 Previsão de Preço")
st.markdown(
    "Compare modelos, veja o desempenho recente e uma projeção de curto prazo do preço médio, "
    "com margem de erro, a partir do histórico mensal da ANP."
)

st.info(
    "📐 **Escalas diferentes:** Holt-Winters trabalha em **R$/litro**. "
    "Random Forest e Gradient Boosting trabalham com **variação mensal (%)** "
    "e depois reconstroem o preço. Compare métricas apenas dentro da mesma escala."
)

with st.expander("ℹ️ Como ler esta página"):
    st.markdown(
        """
- **Comparativo de Modelos**: benchmark técnico dos modelos na validação temporal.
- **Previsto vs Real**: desempenho recente do modelo selecionado fora da amostra.
- **Projeção dos Próximos Meses**: estimativa de até 6 meses, com faixas de 80% e 95%.
- **Contrafactual**: cenário hipotético sem os choques de 2020+, treinado até 2019.

**Resumo:** cada bloco responde uma pergunta diferente.  
Não compare *Previsto vs Real* e *Contrafactual* como se fossem a mesma análise.
        """
    )

st.markdown("---")

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "processed"
CAMINHO_DADOS = DATA_DIR / "agg_mensal_nacional.parquet"
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


def alterado_em(caminho: Path) -> float:
    return caminho.stat().st_mtime if caminho.exists() else 0.0


# a data do arquivo entra como argumento para o cache não devolver dados antigos
@st.cache_data
def carregar_dados(versao: float):
    return pd.read_parquet(CAMINHO_DADOS)


@st.cache_data
def carregar_ipca(versao: float):
    return pd.read_parquet(CAMINHO_IPCA) if CAMINHO_IPCA.exists() else None


@st.cache_data(show_spinner="Calculando análise contrafactual...")
def carregar_contrafactual(df_produto_json: str) -> dict:
    df = pd.read_json(StringIO(df_produto_json), orient="split")
    return analise_contrafactual_holt_winters(df, ano_corte=2019)


@st.cache_data(show_spinner="Comparando modelos...")
def calcular_comparacao(df_produto_json: str) -> pd.DataFrame:
    df = pd.read_json(StringIO(df_produto_json), orient="split")
    df_feat = preparar_features_temporais(
        df,
        coluna_preco="preco_medio",
        target_retorno=True,
    )
    return comparar_modelos(
        df_feat,
        coluna_preco="preco_medio",
        n_splits=5,
        target_retorno=True,
        df_original=df,
    )


try:
    df_mensal = carregar_dados(alterado_em(CAMINHO_DADOS))
except FileNotFoundError:
    st.error("Dados não encontrados. Execute o pipeline ETL primeiro.")
    st.stop()


col1, col2, col3 = st.columns(3)

with col1:
    produto = filtro_combustivel(df_mensal, key="prev_combustivel")

with col2:
    modelo_tipo = st.selectbox(
        "Modelo para comparar",
        ["holt_winters", "random_forest", "gradient_boosting"],
        format_func=lambda x: {
            "holt_winters": "Holt-Winters (Exp. Smoothing)",
            "random_forest": "Random Forest",
            "gradient_boosting": "Gradient Boosting",
        }[x],
        key="prev_modelo",
    )

with col3:
    meses_futuro = st.slider("Meses de projeção", 1, MAX_MESES_PROJECAO, 3, key="prev_meses")

df_ipca = carregar_ipca(alterado_em(CAMINHO_IPCA))
tipo_preco = st.radio(
    "Preço",
    ["Preço nominal", "Preço real (descontando inflação)"],
    horizontal=True,
    disabled=df_ipca is None,
    key="prev_tipo_preco",
)
preco_real = tipo_preco != "Preço nominal"

if df_ipca is None:
    st.caption("Preço real indisponível: rode scripts/atualizar_dados.py para baixar o IPCA.")
elif preco_real:
    st.caption(
        f"Preços corrigidos pelo IPCA, em reais de {df_ipca['data'].max().strftime('%m/%Y')}. "
        "Todos os blocos abaixo usam o preço corrigido."
    )


df_produto = (
    df_mensal[df_mensal["produto_padronizado"] == produto]
    .sort_values(["ano", "mes"])
    .copy()
    .reset_index(drop=True)
)

if preco_real:
    df_produto = calcular_preco_real(df_produto, df_ipca).dropna(subset=["preco_real"])
    df_produto["preco_medio"] = df_produto.pop("preco_real")
    df_produto = df_produto.drop(columns="preco_mediano").reset_index(drop=True)

if len(df_produto) < 24:
    st.warning("Dados insuficientes para treinar o modelo (mínimo: 24 meses).")
    st.stop()


sufixo = "_real" if preco_real else ""
modelo_path = MODELS_DIR / f"{produto.replace(' ', '_')}_{modelo_tipo}{sufixo}.joblib"

# modelo salvo antes da última atualização dos dados projetaria a partir do mês errado
dados_em = alterado_em(CAMINHO_DADOS)
if preco_real:
    dados_em = max(dados_em, alterado_em(CAMINHO_IPCA))
if modelo_path.exists() and alterado_em(modelo_path) < dados_em:
    modelo_path.unlink()

resultado = None
df_features = None


if modelo_tipo == "holt_winters":
    if modelo_path.exists():
        resultado = joblib.load(modelo_path)
        modelo_obj = resultado.get("modelo")
        is_damped = getattr(getattr(modelo_obj, "model", None), "damped_trend", False)

        if resultado.get("tipo") != "holt_winters" or not is_damped:
            modelo_path.unlink()
            resultado = None

    if resultado is None:
        with st.spinner("Treinando Holt-Winters pela primeira vez (será salvo para uso futuro)..."):
            resultado = treinar_holt_winters(df_produto, coluna_preco="preco_medio")
            joblib.dump(resultado, modelo_path)
        st.caption("✅ Modelo treinado e salvo em disco.")
    else:
        st.caption(
            "✅ Modelo carregado do disco — treinado em "
            f"{pd.Timestamp(modelo_path.stat().st_mtime, unit='s').strftime('%d/%m/%Y %H:%M')}"
        )

    previsoes = prever_holt_winters(resultado, meses_futuro=meses_futuro)

else:
    df_features = preparar_features_temporais(
        df_produto,
        coluna_preco="preco_medio",
        target_retorno=True,
    )

    if modelo_path.exists():
        resultado = joblib.load(modelo_path)

        if not resultado.get("target_retorno", False):
            modelo_path.unlink()
            resultado = None

    if resultado is None:
        with st.spinner("Treinando modelo pela primeira vez (será salvo para uso futuro)..."):
            resultado = treinar_modelo_previsao(
                df_features,
                coluna_preco="preco_medio",
                modelo_tipo=modelo_tipo,
                target_retorno=True,
            )
            joblib.dump(resultado, modelo_path)
        st.caption("✅ Modelo treinado e salvo em disco.")
    else:
        st.caption(
            "✅ Modelo carregado do disco — treinado em "
            f"{pd.Timestamp(modelo_path.stat().st_mtime, unit='s').strftime('%d/%m/%Y %H:%M')}"
        )

    previsoes = prever_proximo_periodo(
        resultado,
        df_features,
        meses_futuro=meses_futuro,
        target_retorno=True,
    )


st.markdown("---")
st.subheader("1) Comparativo de Modelos")
st.caption(
    "Benchmark técnico com validação temporal. Este bloco mostra desempenho dos modelos, "
    "não define sozinho qual cenário futuro deve ser lido como principal."
)

df_produto_json = df_produto.to_json(orient="split", date_format="iso", double_precision=15)
df_cmp = calcular_comparacao(df_produto_json)

df_ml = df_cmp[df_cmp["Escala"] == "Variação %"]
if not df_ml.empty:
    st.info(
        "Prever a variação mensal do preço é difícil: é normal o R² ficar perto de zero ou "
        "negativo. Compare cada modelo com os baselines (repetir a última variação ou a média "
        "dos últimos 3 meses) antes de confiar nele."
    )

df_hw_row = df_cmp[df_cmp["Modelo"] == "Holt-Winters"]
if not df_hw_row.empty:
    hw_mae = df_hw_row["MAE (média)"].iloc[0]
    hw_r2 = df_hw_row["R² (média)"].iloc[0]
    hw_r2_nota = (
        " R² negativo pode ocorrer em séries com quebras estruturais; prefira o MAE na leitura principal."
        if hw_r2 < 0
        else ""
    )

    st.info(
        f"🌊 **Holt-Winters** trabalha em preço. "
        f"Na validação, teve MAE de **R\\$ {hw_mae:.2f}/litro** e R² de **{hw_r2:.4f}**."
        f"{hw_r2_nota}"
    )

st.dataframe(df_cmp, width="stretch", hide_index=True)


st.markdown("---")
st.subheader("2) Validação Recente — Previsto vs Real")
st.caption(
    "Mostra como o modelo selecionado se saiu no teste mais recente (*out-of-sample*). "
    "Não é a mesma pergunta do contrafactual."
)

if modelo_tipo == "holt_winters":
    fig_pvr = plot_holt_winters_vs_real(resultado, df_produto, coluna_preco="preco_medio")
else:
    fig_pvr = plot_previsto_vs_real(resultado, df_features, coluna_preco="preco_medio")

st.plotly_chart(fig_pvr, width="stretch")


st.markdown("---")
st.subheader("Métricas do Modelo Selecionado")
st.caption(
    "Validação cruzada temporal com 5 janelas. Interprete MAE/RMSE junto com a escala do modelo."
)

_nomes_modelo = {
    "holt_winters": "Holt-Winters",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

_linha_cmp = df_cmp[df_cmp["Modelo"] == _nomes_modelo[modelo_tipo]]

if not _linha_cmp.empty:
    mae_med = float(_linha_cmp["MAE (média)"].values[0])
    mae_std = float(_linha_cmp["MAE (std)"].values[0])
    rmse_med = float(_linha_cmp["RMSE (média)"].values[0])
    rmse_std = float(_linha_cmp["RMSE (std)"].values[0])
    r2_med = float(_linha_cmp["R² (média)"].values[0])
    r2_std = float(_linha_cmp["R² (std)"].values[0])
else:
    metricas = resultado["metricas_cv"]
    mae_med, mae_std = metricas["mae"]["media"], metricas["mae"]["std"]
    rmse_med, rmse_std = metricas["rmse"]["media"], metricas["rmse"]["std"]
    r2_med, r2_std = metricas["r2"]["media"], metricas["r2"]["std"]


col1, col2, col3 = st.columns(3)

if modelo_tipo == "holt_winters":
    card_metrica(col1, "MAE", f"R$ {mae_med:.2f}")
    col1.caption(f"Erro médio em R$/litro · DP: ±{mae_std:.2f}")

    card_metrica(col2, "RMSE", f"R$ {rmse_med:.2f}")
    col2.caption(f"Penaliza erros maiores · DP: ±{rmse_std:.2f}")

    card_metrica(col3, "R²", f"{r2_med:.4f}")
    col3.caption(f"Variância explicada · DP: ±{r2_std:.4f}")
    col3.caption("Em séries com quebras estruturais, use o MAE como leitura principal.")

    pct_erro = (mae_med / 6.0) * 100
    st.info(
        f"Leitura prática: MAE de **R\\$ {mae_med:.2f}** equivale a erro médio próximo de "
        f"**{pct_erro:.0f}%** para um preço de referência de **R\\$ 6,00**."
    )

else:
    card_metrica(col1, "MAE", f"{mae_med:.4f}")
    col1.caption(f"Erro médio em variação mensal · DP: ±{mae_std:.4f}")

    card_metrica(col2, "RMSE", f"{rmse_med:.4f}")
    col2.caption(f"Penaliza erros maiores · DP: ±{rmse_std:.4f}")

    card_metrica(col3, "R²", f"{r2_med:.4f}")
    col3.caption(f"Variância explicada · DP: ±{r2_std:.4f}")


st.markdown("---")

if modelo_tipo == "holt_winters":
    df_historico = df_produto.copy()
    df_historico["data"] = construir_coluna_data(df_historico)
    df_historico = df_historico.sort_values("data").reset_index(drop=True)
else:
    df_historico = df_features.copy()
    df_historico["data"] = construir_coluna_data(df_historico)


st.subheader("3) Projeção dos Próximos Meses")

st.caption(
    "Linha central e faixas de 80% e 95% (ETS com tendência amortecida). "
    f"A linha cinza é o {_nomes_modelo[modelo_tipo]}, só para comparar. "
    "O gráfico mostra os últimos 36 meses."
)

try:
    projecao = projetar_com_faixa(df_produto, meses_futuro=meses_futuro)
except ValueError as e:
    st.warning(str(e))
    st.stop()

fig = grafico_previsao(
    df_historico.tail(36), projecao, previsoes, nome_comparacao=_nomes_modelo[modelo_tipo]
)
st.plotly_chart(fig, width="stretch")

st.warning(
    "**Limitações.** Esta projeção usa só o histórico de preços. Ela não captura política, "
    "guerra nem decisões da Petrobras. Serve para ver a tendência de curto prazo, com margem "
    "de erro, e o valor observado pode ficar fora da faixa. No teste com a gasolina (2023 a 2025), "
    "repetir o último preço errou menos do que a linha central."
)


st.subheader("Projeção Detalhada")

tabela_prev = projecao[["data", "preco_medio", "variacao_prevista"]].copy()
tabela_prev.columns = ["Data", "Preço Projetado (R$)", "Variação (%)"]
for nivel in (80, 95):
    tabela_prev[f"Faixa de {nivel}% (R$)"] = [
        f"{inf:.2f} a {sup:.2f}" for inf, sup in zip(projecao[f"inf_{nivel}"], projecao[f"sup_{nivel}"])
    ]

_MESES_PT = {
    1: "Janeiro",
    2: "Fevereiro",
    3: "Março",
    4: "Abril",
    5: "Maio",
    6: "Junho",
    7: "Julho",
    8: "Agosto",
    9: "Setembro",
    10: "Outubro",
    11: "Novembro",
    12: "Dezembro",
}

tabela_prev["Data"] = tabela_prev["Data"].apply(lambda d: f"{_MESES_PT[d.month]} {d.year}")
tabela_prev["Preço Projetado (R$)"] = tabela_prev["Preço Projetado (R$)"].round(2)
tabela_prev["Variação (%)"] = (tabela_prev["Variação (%)"] * 100).round(2).astype(str) + "%"

st.dataframe(tabela_prev, width="stretch", hide_index=True)


if modelo_tipo != "holt_winters":
    with st.expander("📊 Importância das Features"):
        st.dataframe(resultado["importancia_features"], width="stretch", hide_index=True)


st.markdown("---")
st.subheader("4) Contrafactual — Treino até 2019")
st.caption(
    "Cenário hipotético: como seria a trajetória do preço sem os choques de 2020+. "
    "É análise de cenário, não métrica de acurácia."
)

try:
    resultado_cf = carregar_contrafactual(df_produto_json)
    fig_cf = plot_contrafactual(resultado_cf["df_contrafactual"], ano_corte=2019)
    st.plotly_chart(fig_cf, width="stretch")

    resumo_cf = resultado_cf["resumo"]
    col1, col2, col3 = st.columns(3)

    card_metrica(
        col1,
        "Maior impacto",
        f"R$ {resumo_cf['max_diferenca_absoluta']:.2f}",
        resumo_cf["mes_maior_impacto"],
    )
    card_metrica(col2, "Diferença média", f"R$ {resumo_cf['media_diferenca']:.2f}")
    card_metrica(col3, "Diferença máxima %", f"{resumo_cf['max_diferenca_pct']:.1f}%")

    st.caption(
        "Leitura correta: diferença entre o preço real observado e a trajetória esperada por "
        "tendência e sazonalidade pré-choques. Fatores posteriores a 2019 não entram neste cenário."
    )

except ValueError as e:
    st.info(f"Análise contrafactual indisponível para {produto}: {e}")


st.markdown("---")
st.caption(
    "**Metodologia:** CRISP-DM · **Validação:** TimeSeriesSplit (5 janelas) · "
    "**Holt-Winters:** trend=add, seasonal=add, seasonal_periods=12"
)
st.caption(
    "**RF/GB:** lags (1–6), médias móveis (3m/6m) e sazonalidade"
)
