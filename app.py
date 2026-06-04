from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

from src.discurso_ml import ClassificadorDiplomatico

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "modelo_discurso.pkl"
METRICS_PATH = BASE_DIR / "models" / "metricas_treino.json"

EXEMPLOS = {
    "Cooperação humanitária": (
        "O governo reafirma sua disposição de cooperar com os países vizinhos "
        "em ações humanitárias e negociações multilaterais."
    ),
    "Tensão diplomática": (
        "O ministério condena a violação territorial e exige uma resposta imediata "
        "das autoridades envolvidas."
    ),
    "Nota institucional": (
        "A delegação informa que a reunião bilateral ocorrerá na próxima semana, "
        "conforme agenda previamente definida."
    ),
}

TOM_LABELS = {
    "cooperativo": "Cooperativo",
    "confrontacional": "Confrontacional",
    "neutro": "Neutro",
}

PRIORIDADE_LABELS = {
    "baixa": "Baixa",
    "media": "Média",
    "alta": "Alta",
}

TOM_INTERPRETACOES = {
    "cooperativo": "O texto indica abertura ao diálogo, cooperação ou negociação.",
    "confrontacional": (
        "O texto apresenta sinais de tensão, cobrança, condenação ou conflito diplomático."
    ),
    "neutro": (
        "O texto possui linguagem informativa ou institucional, sem forte carga cooperativa "
        "ou confrontacional."
    ),
}

PRIORIDADE_INTERPRETACOES = {
    "alta": "O conteúdo pode exigir atenção diplomática imediata.",
    "media": "O conteúdo possui relevância moderada para acompanhamento.",
    "baixa": "O conteúdo parece ter menor urgência diplomática.",
}


def configurar_pagina() -> None:
    st.set_page_config(
        page_title="Classificador Diplomático",
        page_icon="🌐",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def aplicar_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-a: #060914;
            --bg-b: #0a1022;
            --glass: rgba(255, 255, 255, 0.075);
            --glass-strong: rgba(255, 255, 255, 0.12);
            --stroke: rgba(255, 255, 255, 0.18);
            --stroke-soft: rgba(255, 255, 255, 0.10);
            --text: #f4f8ff;
            --muted: #aab7cc;
            --cyan: #5ee7df;
            --blue: #74a7ff;
            --violet: #9d7cff;
            --green: #7dffb2;
            --gold: #ffd76e;
            --red: #ff756f;
            --orange: #ffad66;
            --shadow: rgba(0, 0, 0, 0.34);
        }

        #MainMenu, footer, header { visibility: hidden; }

        .stApp {
            background:
                radial-gradient(circle at 18% 12%, rgba(94, 231, 223, 0.23), transparent 26rem),
                radial-gradient(circle at 82% 8%, rgba(157, 124, 255, 0.22), transparent 28rem),
                radial-gradient(circle at 72% 78%, rgba(125, 255, 178, 0.12), transparent 26rem),
                linear-gradient(145deg, var(--bg-a), var(--bg-b) 58%, #05070d);
            color: var(--text);
        }

        .main .block-container {
            max-width: 1220px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(12, 18, 38, 0.92), rgba(7, 11, 24, 0.96));
            border-right: 1px solid var(--stroke-soft);
            box-shadow: 20px 0 60px rgba(0, 0, 0, 0.22);
        }

        [data-testid="stSidebar"] * {
            color: var(--text);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
            color: var(--muted);
            line-height: 1.5;
        }

        .glass {
            position: relative;
            overflow: hidden;
            border: 1px solid var(--stroke);
            border-radius: 18px;
            background:
                linear-gradient(145deg, rgba(255, 255, 255, 0.13), rgba(255, 255, 255, 0.055));
            box-shadow: 0 24px 72px var(--shadow), inset 0 1px 0 rgba(255, 255, 255, 0.16);
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
        }

        .hero {
            padding: 2.15rem 2.2rem;
            margin-bottom: 1.25rem;
        }

        .hero:before {
            content: "";
            position: absolute;
            inset: 0;
            background:
                linear-gradient(90deg, rgba(94, 231, 223, 0.16), transparent 32%),
                linear-gradient(135deg, transparent, rgba(157, 124, 255, 0.13));
            pointer-events: none;
        }

        .hero-content {
            position: relative;
            z-index: 1;
        }

        .hero h1 {
            margin: 0 0 0.65rem 0;
            color: var(--text);
            font-size: 3.1rem;
            line-height: 1.05;
            letter-spacing: 0;
        }

        .hero h2 {
            margin: 0 0 0.9rem 0;
            color: #dfe9ff;
            font-size: 1.18rem;
            line-height: 1.42;
            font-weight: 650;
            letter-spacing: 0;
        }

        .hero p {
            max-width: 820px;
            margin: 0;
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.65;
        }

        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin-top: 1.25rem;
        }

        .pill {
            display: inline-flex;
            align-items: center;
            border: 1px solid rgba(255, 255, 255, 0.18);
            border-radius: 999px;
            padding: 0.42rem 0.72rem;
            background: rgba(255, 255, 255, 0.08);
            color: #eaf2ff;
            font-weight: 750;
            font-size: 0.86rem;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.10);
        }

        .section-card {
            padding: 1.25rem;
            margin: 0.85rem 0 1.1rem 0;
        }

        .section-title {
            color: var(--text);
            font-size: 1.1rem;
            font-weight: 800;
            margin-bottom: 0.75rem;
        }

        .helper {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0.2rem 0 0.8rem 0;
        }

        .result-card {
            min-height: 230px;
            padding: 1.25rem;
        }

        .card-kicker {
            color: var(--muted);
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            margin-bottom: 0.75rem;
        }

        .label {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            padding: 0.52rem 0.86rem;
            color: #07111f;
            font-weight: 900;
            font-size: 1rem;
            margin-bottom: 0.9rem;
        }

        .label-cooperativo { background: linear-gradient(135deg, var(--green), var(--cyan)); }
        .label-confrontacional { background: linear-gradient(135deg, var(--red), var(--orange)); }
        .label-neutro { background: linear-gradient(135deg, #a9c5ff, #d8e4ff); }
        .label-baixa { background: linear-gradient(135deg, var(--green), #b8ffcf); }
        .label-media { background: linear-gradient(135deg, var(--gold), #ffeaa6); }
        .label-alta { background: linear-gradient(135deg, #ff6f9a, var(--red)); }

        .confidence {
            color: #dfe9ff;
            font-size: 1.85rem;
            font-weight: 900;
            margin: 0.15rem 0 0.2rem 0;
        }

        .interpretation {
            color: #e7efff;
            font-size: 1rem;
            line-height: 1.62;
            margin: 0;
        }

        .footer-card {
            padding: 1rem 1.2rem;
            color: var(--muted);
            text-align: center;
            font-size: 0.94rem;
        }

        .status-ok {
            display: inline-block;
            color: #08111f;
            background: linear-gradient(135deg, var(--green), var(--cyan));
            border-radius: 999px;
            padding: 0.36rem 0.72rem;
            font-weight: 850;
        }

        .status-missing {
            display: inline-block;
            color: #1b0808;
            background: linear-gradient(135deg, var(--red), var(--orange));
            border-radius: 999px;
            padding: 0.36rem 0.72rem;
            font-weight: 850;
        }

        .stTextArea textarea {
            min-height: 260px;
            border-radius: 16px !important;
            border: 1px solid rgba(94, 231, 223, 0.28) !important;
            background: rgba(5, 9, 18, 0.72) !important;
            color: var(--text) !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.08),
                0 16px 36px rgba(0, 0, 0, 0.18);
        }

        .stTextArea textarea:focus {
            border-color: rgba(94, 231, 223, 0.75) !important;
            box-shadow: 0 0 0 1px rgba(94, 231, 223, 0.35), 0 18px 42px rgba(0, 0, 0, 0.24);
        }

        .stButton > button {
            width: 100%;
            min-height: 3.05rem;
            border-radius: 14px;
            border: 1px solid rgba(255, 255, 255, 0.18);
            background: linear-gradient(135deg, rgba(94, 231, 223, 0.92), rgba(125, 255, 178, 0.9));
            color: #07111f;
            font-weight: 900;
            box-shadow: 0 16px 34px rgba(94, 231, 223, 0.18);
        }

        .stButton > button:hover {
            border-color: rgba(255, 255, 255, 0.56);
            filter: brightness(1.06);
            color: #07111f;
        }

        .stButton > button[kind="secondary"] {
            background: rgba(255, 255, 255, 0.08);
            color: var(--text);
            box-shadow: none;
        }

        .stProgress > div > div > div {
            background: linear-gradient(90deg, var(--cyan), var(--violet), var(--green));
        }

        div[data-testid="stExpander"] {
            border: 1px solid var(--stroke);
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.07);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
        }

        div[data-testid="metric-container"] {
            border: 1px solid var(--stroke-soft);
            border-radius: 14px;
            background: rgba(255, 255, 255, 0.07);
            padding: 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def carregar_modelo(caminho_modelo: str) -> ClassificadorDiplomatico:
    return ClassificadorDiplomatico.carregar(caminho_modelo)


@st.cache_data(show_spinner=False)
def carregar_metricas(caminho_metricas: str) -> Optional[Dict[str, Any]]:
    caminho = Path(caminho_metricas)
    if not caminho.exists():
        return None

    with caminho.open("r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def percentual(valor: float) -> str:
    return f"{valor * 100:.0f}%"


def definir_texto_exemplo(texto: str) -> None:
    st.session_state["texto_comunicado"] = texto


def limpar_texto() -> None:
    st.session_state["texto_comunicado"] = ""
    st.session_state.pop("resultado", None)


def render_sidebar() -> None:
    st.sidebar.markdown("## Classificador Diplomático")
    st.sidebar.markdown("**Tema:** Ciências Políticas")
    st.sidebar.markdown("**Subtema:** Relações Internacionais e Exteriores")
    st.sidebar.markdown("**Biblioteca principal:** scikit-learn")
    st.sidebar.markdown("**Modelo:** TF-IDF + Logistic Regression")
    st.sidebar.markdown("**Saídas:**")
    st.sidebar.markdown("- Tom diplomático")
    st.sidebar.markdown("- Prioridade diplomática")
    st.sidebar.divider()

    if MODEL_PATH.exists():
        st.sidebar.markdown('<span class="status-ok">Modelo carregado</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown(
            '<span class="status-missing">Modelo não encontrado</span>',
            unsafe_allow_html=True,
        )


def render_hero() -> None:
    st.markdown(
        """
        <section class="glass hero">
            <div class="hero-content">
                <h1>Classificador Diplomático</h1>
                <h2>Análise de tom e prioridade diplomática com Machine Learning</h2>
                <p>
                    Sistema de apoio à triagem de comunicados internacionais,
                    notas oficiais e discursos institucionais.
                </p>
                <div class="badge-row">
                    <span class="pill">NLP</span>
                    <span class="pill">Relações Internacionais</span>
                    <span class="pill">Machine Learning</span>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_exemplos() -> None:
    st.markdown('<div class="section-title">Exemplos rápidos</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        st.button(
            "Cooperação humanitária",
            on_click=definir_texto_exemplo,
            args=(EXEMPLOS["Cooperação humanitária"],),
        )
    with col2:
        st.button(
            "Tensão diplomática",
            on_click=definir_texto_exemplo,
            args=(EXEMPLOS["Tensão diplomática"],),
        )
    with col3:
        st.button(
            "Nota institucional",
            on_click=definir_texto_exemplo,
            args=(EXEMPLOS["Nota institucional"],),
        )


def analisar(texto: str) -> Optional[Dict[str, Any]]:
    if not texto.strip():
        st.warning("Digite ou cole um comunicado diplomático antes de analisar.")
        return None

    if not MODEL_PATH.exists():
        st.error("Modelo não encontrado. Execute primeiro: `python treinar.py`")
        return None

    try:
        classificador = carregar_modelo(str(MODEL_PATH))
        return classificador.prever(texto)
    except Exception:
        st.error(
            "Não foi possível carregar o modelo. Execute novamente o treinamento com "
            "`python treinar.py`."
        )
        return None


def render_entrada() -> None:
    st.markdown(
        """
        <section class="glass section-card">
            <div class="section-title">Comunicado diplomático</div>
            <p class="helper">
                Cole uma nota oficial, pronunciamento institucional ou trecho de discurso
                para classificar o tom e a prioridade diplomática.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    texto = st.text_area(
        "Comunicado diplomático",
        key="texto_comunicado",
        placeholder="Cole aqui uma nota diplomática, comunicado oficial ou discurso institucional...",
        label_visibility="collapsed",
    )

    col_acao, col_limpar = st.columns([2.1, 1])
    with col_acao:
        if st.button("Analisar comunicado", type="primary"):
            st.session_state["resultado"] = analisar(texto)
    with col_limpar:
        st.button("Limpar texto", on_click=limpar_texto)


def render_result_card(titulo: str, rotulo: str, classe: str, confianca: float) -> None:
    st.markdown(
        f"""
        <div class="glass result-card">
            <div class="card-kicker">{titulo}</div>
            <span class="label label-{classe}">{rotulo}</span>
            <div class="confidence">{percentual(confianca)}</div>
            <p class="helper">Confiança da previsão</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(max(0.0, min(1.0, confianca)))


def render_resultado(resultado: Dict[str, Any]) -> None:
    tom = str(resultado["tom_diplomatico"])
    prioridade = str(resultado["prioridade_diplomatica"])
    confianca_tom = float(resultado["confianca_tom"])
    confianca_prioridade = float(resultado["confianca_prioridade"])
    interpretacao = (
        f"{TOM_INTERPRETACOES.get(tom, '')} "
        f"{PRIORIDADE_INTERPRETACOES.get(prioridade, '')}"
    )

    st.markdown("## Resultado da classificação")
    col_tom, col_prioridade, col_leitura = st.columns([1, 1, 1.18])

    with col_tom:
        render_result_card(
            "Tom Diplomático",
            TOM_LABELS.get(tom, tom.title()),
            tom,
            confianca_tom,
        )

    with col_prioridade:
        render_result_card(
            "Prioridade Diplomática",
            PRIORIDADE_LABELS.get(prioridade, prioridade.title()),
            prioridade,
            confianca_prioridade,
        )

    with col_leitura:
        st.markdown(
            f"""
            <div class="glass result-card">
                <div class="card-kicker">Leitura analítica</div>
                <p class="interpretation">{interpretacao}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_metricas() -> None:
    metricas = carregar_metricas(str(METRICS_PATH))
    if not metricas:
        return

    dataset = metricas.get("dataset", {})
    tom = metricas.get("tom_diplomatico", {})
    prioridade = metricas.get("prioridade_diplomatica", {})

    with st.expander("Métricas do treinamento", expanded=False):
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy do tom", f"{float(tom.get('accuracy', 0.0)):.4f}")
        col2.metric("Accuracy da prioridade", f"{float(prioridade.get('accuracy', 0.0)):.4f}")
        col3.metric("Linhas finais", dataset.get("linhas_finais", "N/D"))

        dist_tom = dataset.get("distribuicao_tom_diplomatico")
        dist_prioridade = dataset.get("distribuicao_prioridade_diplomatica")

        if dist_tom:
            st.markdown("**Distribuição do tom diplomático**")
            st.dataframe(
                [{"Classe": classe, "Amostras": total} for classe, total in dist_tom.items()],
                use_container_width=True,
                hide_index=True,
            )

        if dist_prioridade:
            st.markdown("**Distribuição da prioridade diplomática**")
            st.dataframe(
                [
                    {"Classe": classe, "Amostras": total}
                    for classe, total in dist_prioridade.items()
                ],
                use_container_width=True,
                hide_index=True,
            )


def render_rodape() -> None:
    st.markdown(
        """
        <section class="glass footer-card">
            Projeto acadêmico desenvolvido para a disciplina Novas Tecnologias,
            com foco em Ciências Políticas — Relações Internacionais e Exteriores.
        </section>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    configurar_pagina()
    aplicar_css()

    if "texto_comunicado" not in st.session_state:
        st.session_state["texto_comunicado"] = ""

    render_sidebar()
    render_hero()
    render_exemplos()
    render_entrada()

    resultado = st.session_state.get("resultado")
    if resultado:
        render_resultado(resultado)

    render_metricas()
    render_rodape()


if __name__ == "__main__":
    main()
