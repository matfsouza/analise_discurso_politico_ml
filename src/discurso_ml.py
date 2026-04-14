from __future__ import annotations

import json
import pickle
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

MODEL_ARTIFACT_VERSION = "2.1.0"
RANDOM_STATE_PADRAO = 42
COLUNAS_OBRIGATORIAS = {"texto", "tom_diplomatico", "prioridade_diplomatica"}
CLASSES_TOM = ("cooperativo", "confrontacional", "neutro")
CLASSES_PRIORIDADE = ("baixa", "media", "alta")

STOPWORDS_PT = {
    "a",
    "ao",
    "aos",
    "as",
    "com",
    "como",
    "da",
    "das",
    "de",
    "do",
    "dos",
    "e",
    "ela",
    "ele",
    "em",
    "entre",
    "essa",
    "esse",
    "esta",
    "este",
    "eu",
    "ha",
    "isso",
    "isto",
    "ja",
    "mais",
    "mas",
    "me",
    "na",
    "nas",
    "no",
    "nos",
    "o",
    "os",
    "ou",
    "para",
    "por",
    "que",
    "quem",
    "se",
    "sem",
    "seu",
    "sua",
    "suas",
    "tambem",
    "tem",
    "um",
    "uma",
}


def remover_acentos(texto: str) -> str:
    normalizado = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in normalizado if not unicodedata.combining(ch))


def normalizar_rotulo(valor: Any) -> str:
    if pd.isna(valor):
        return ""
    texto = remover_acentos(str(valor).strip().lower())
    return re.sub(r"\s+", " ", texto)


def preprocessar_texto(texto: str) -> str:
    if pd.isna(texto):
        return ""

    texto_normalizado = remover_acentos(str(texto).lower())
    texto_normalizado = re.sub(r"http\S+|www\.\S+", " ", texto_normalizado)
    texto_normalizado = re.sub(r"[^a-zA-Z\s]", " ", texto_normalizado)
    texto_normalizado = re.sub(r"\s+", " ", texto_normalizado).strip()

    tokens = []
    for token in texto_normalizado.split():
        if token not in STOPWORDS_PT:
            tokens.append(token)
    return " ".join(tokens)


def detectar_separador_csv(caminho_csv: Path | str) -> str:
    caminho = Path(caminho_csv)
    candidatos = [",", ";", "\t"]
    melhor_sep = ","
    melhor_qtd_colunas = 0

    for sep in candidatos:
        try:
            parcial = pd.read_csv(caminho, sep=sep, encoding="utf-8-sig", nrows=20)
        except Exception:
            continue

        colunas = [str(col).strip().lower() for col in parcial.columns]
        qtd_colunas = len(colunas)
        if COLUNAS_OBRIGATORIAS.issubset(set(colunas)):
            return sep
        if qtd_colunas > melhor_qtd_colunas:
            melhor_qtd_colunas = qtd_colunas
            melhor_sep = sep

    return melhor_sep


def carregar_dataset(caminho_csv: Path | str, separador: Optional[str] = None) -> pd.DataFrame:
    caminho = Path(caminho_csv)
    if not caminho.exists():
        raise FileNotFoundError(f"Dataset nao encontrado em: {caminho}")

    sep = separador or detectar_separador_csv(caminho)
    df = pd.read_csv(caminho, sep=sep, encoding="utf-8-sig")
    df.columns = [str(col).strip().lower() for col in df.columns]

    colunas_ausentes = COLUNAS_OBRIGATORIAS - set(df.columns)
    if colunas_ausentes:
        raise ValueError(
            f"Dataset invalido. Colunas ausentes: {sorted(colunas_ausentes)}. "
            f"Separador detectado: '{sep}'."
        )

    return df


def _distribuicao_serie(serie: pd.Series) -> Dict[str, int]:
    return {str(k): int(v) for k, v in serie.value_counts().to_dict().items()}


def _taxa_desbalanceamento(distribuicao: Dict[str, int]) -> float:
    valores = [v for v in distribuicao.values() if v > 0]
    if not valores:
        return 0.0
    return float(max(valores) / min(valores))


def validar_dataset(
    df: pd.DataFrame,
    min_por_classe: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    trabalho = df.copy()
    relatorio: Dict[str, Any] = {
        "linhas_iniciais": int(len(trabalho)),
        "nulos_por_coluna": {},
        "linhas_removidas_nulos": 0,
        "linhas_removidas_texto_vazio": 0,
        "duplicados_texto": 0,
        "distribuicao_tom_diplomatico": {},
        "distribuicao_prioridade_diplomatica": {},
        "desbalanceamento_tom": 0.0,
        "desbalanceamento_prioridade": 0.0,
        "avisos": [],
    }

    for coluna in COLUNAS_OBRIGATORIAS:
        relatorio["nulos_por_coluna"][coluna] = int(trabalho[coluna].isna().sum())

    antes_nulos = len(trabalho)
    trabalho = trabalho.dropna(subset=list(COLUNAS_OBRIGATORIAS))
    relatorio["linhas_removidas_nulos"] = int(antes_nulos - len(trabalho))

    trabalho["texto"] = trabalho["texto"].astype(str).str.strip()
    trabalho["tom_diplomatico"] = trabalho["tom_diplomatico"].apply(normalizar_rotulo)
    trabalho["prioridade_diplomatica"] = trabalho["prioridade_diplomatica"].apply(normalizar_rotulo)

    antes_texto_vazio = len(trabalho)
    trabalho = trabalho[trabalho["texto"] != ""]
    relatorio["linhas_removidas_texto_vazio"] = int(antes_texto_vazio - len(trabalho))

    relatorio["duplicados_texto"] = int(trabalho["texto"].duplicated().sum())
    trabalho = trabalho.drop_duplicates(subset=["texto", "tom_diplomatico", "prioridade_diplomatica"])

    classes_tom_invalidas = sorted(set(trabalho["tom_diplomatico"]) - set(CLASSES_TOM))
    classes_prioridade_invalidas = sorted(
        set(trabalho["prioridade_diplomatica"]) - set(CLASSES_PRIORIDADE)
    )
    if classes_tom_invalidas:
        raise ValueError(
            "Classe invalida em 'tom_diplomatico': "
            f"{classes_tom_invalidas}. Classes validas: {CLASSES_TOM}"
        )
    if classes_prioridade_invalidas:
        raise ValueError(
            "Classe invalida em 'prioridade_diplomatica': "
            f"{classes_prioridade_invalidas}. Classes validas: {CLASSES_PRIORIDADE}"
        )

    dist_tom = _distribuicao_serie(trabalho["tom_diplomatico"])
    dist_prioridade = _distribuicao_serie(trabalho["prioridade_diplomatica"])
    relatorio["distribuicao_tom_diplomatico"] = dist_tom
    relatorio["distribuicao_prioridade_diplomatica"] = dist_prioridade
    relatorio["desbalanceamento_tom"] = _taxa_desbalanceamento(dist_tom)
    relatorio["desbalanceamento_prioridade"] = _taxa_desbalanceamento(dist_prioridade)

    menor_tom = min(dist_tom.values()) if dist_tom else 0
    menor_prio = min(dist_prioridade.values()) if dist_prioridade else 0
    if menor_tom < min_por_classe:
        raise ValueError(
            f"Classe de tom com poucas amostras ({menor_tom}). Minimo recomendado: {min_por_classe}."
        )
    if menor_prio < min_por_classe:
        raise ValueError(
            "Classe de prioridade com poucas amostras "
            f"({menor_prio}). Minimo recomendado: {min_por_classe}."
        )

    if relatorio["desbalanceamento_tom"] > 2.0:
        relatorio["avisos"].append(
            "Desbalanceamento alto em tom_diplomatico. Considere coletar mais dados."
        )
    if relatorio["desbalanceamento_prioridade"] > 2.0:
        relatorio["avisos"].append(
            "Desbalanceamento alto em prioridade_diplomatica. Considere coletar mais dados."
        )

    relatorio["linhas_finais"] = int(len(trabalho))
    return trabalho.reset_index(drop=True), relatorio


def _construir_pipeline(random_state: int, alvo: str) -> Pipeline:
    if alvo == "tom_diplomatico":
        min_df = 2
        max_df = 0.95
        c_param = 2.0
    elif alvo == "prioridade_diplomatica":
        min_df = 1
        max_df = 0.98
        c_param = 1.4
    else:
        raise ValueError(f"Alvo desconhecido para pipeline: {alvo}")

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocessar_texto,
                    ngram_range=(1, 2),
                    min_df=min_df,
                    max_df=max_df,
                    sublinear_tf=True,
                ),
            ),
            (
                "logreg",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    C=c_param,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )


def _escolher_estratificacao(df: pd.DataFrame) -> Tuple[Optional[pd.Series], str]:
    combinada = df["tom_diplomatico"] + "__" + df["prioridade_diplomatica"]
    if combinada.value_counts().min() >= 2:
        return combinada, "combinada"
    if df["tom_diplomatico"].value_counts().min() >= 2:
        return df["tom_diplomatico"], "tom_diplomatico"
    if df["prioridade_diplomatica"].value_counts().min() >= 2:
        return df["prioridade_diplomatica"], "prioridade_diplomatica"
    return None, "nenhuma"


def _metricas_alvo(y_true: pd.Series, y_pred: Iterable[str], labels: List[str]) -> Dict[str, Any]:
    matriz = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, zero_division=0, output_dict=True
        ),
        "confusion_matrix": matriz.tolist(),
        "confusion_matrix_labels": labels,
    }


@dataclass
class ClassificadorDiplomatico:
    pipeline_tom: Pipeline
    pipeline_prioridade: Pipeline
    metadata: Dict[str, Any]

    def prever(self, texto: str) -> Dict[str, Any]:
        texto_limpo = str(texto).strip()
        if not texto_limpo:
            raise ValueError("Texto vazio. Digite um comunicado ou discurso valido.")

        pred_tom = str(self.pipeline_tom.predict([texto_limpo])[0])
        pred_prio = str(self.pipeline_prioridade.predict([texto_limpo])[0])

        proba_tom = self.pipeline_tom.predict_proba([texto_limpo])[0]
        proba_prio = self.pipeline_prioridade.predict_proba([texto_limpo])[0]
        conf_tom = float(max(proba_tom))
        conf_prio = float(max(proba_prio))

        return {
            "tom_diplomatico": pred_tom,
            "prioridade_diplomatica": pred_prio,
            "confianca_tom": conf_tom,
            "confianca_prioridade": conf_prio,
        }

    def salvar(self, caminho_modelo: Path | str) -> None:
        caminho = Path(caminho_modelo)
        caminho.parent.mkdir(parents=True, exist_ok=True)

        artefato = {
            "artifact_version": MODEL_ARTIFACT_VERSION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "pipeline_tom": self.pipeline_tom,
            "pipeline_prioridade": self.pipeline_prioridade,
            "metadata": self.metadata,
        }
        with caminho.open("wb") as arquivo:
            pickle.dump(artefato, arquivo)

    @classmethod
    def carregar(cls, caminho_modelo: Path | str) -> "ClassificadorDiplomatico":
        caminho = Path(caminho_modelo)
        if not caminho.exists():
            raise FileNotFoundError(
                f"Modelo nao encontrado em: {caminho}. Rode 'python treinar.py' antes de prever."
            )

        with caminho.open("rb") as arquivo:
            artefato = pickle.load(arquivo)

        chaves_esperadas = {"artifact_version", "pipeline_tom", "pipeline_prioridade", "metadata"}
        if not isinstance(artefato, dict) or not chaves_esperadas.issubset(set(artefato.keys())):
            raise ValueError(
                "Arquivo de modelo invalido ou antigo. Treine novamente para gerar um artefato compativel."
            )

        versao = str(artefato.get("artifact_version", ""))
        if versao != MODEL_ARTIFACT_VERSION:
            raise ValueError(
                f"Versao do artefato incompativel ({versao}). "
                f"Esperado: {MODEL_ARTIFACT_VERSION}. Treine novamente."
            )

        return cls(
            pipeline_tom=artefato["pipeline_tom"],
            pipeline_prioridade=artefato["pipeline_prioridade"],
            metadata=artefato.get("metadata", {}),
        )


def treinar_modelos(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE_PADRAO,
    test_size: float = 0.25,
) -> Tuple[ClassificadorDiplomatico, Dict[str, Any]]:
    if len(df) < 12:
        raise ValueError("Dataset muito pequeno. Use ao menos 12 linhas.")

    df_validado, relatorio_dataset = validar_dataset(df)
    estrato, nome_estrato = _escolher_estratificacao(df_validado)

    x = df_validado["texto"]
    y_tom = df_validado["tom_diplomatico"]
    y_prio = df_validado["prioridade_diplomatica"]

    (
        x_train,
        x_test,
        y_tom_train,
        y_tom_test,
        y_prio_train,
        y_prio_test,
    ) = train_test_split(
        x,
        y_tom,
        y_prio,
        test_size=test_size,
        random_state=random_state,
        stratify=estrato,
    )

    pipeline_tom = _construir_pipeline(
        random_state=random_state,
        alvo="tom_diplomatico",
    )
    pipeline_prio = _construir_pipeline(
        random_state=random_state,
        alvo="prioridade_diplomatica",
    )

    pipeline_tom.fit(x_train, y_tom_train)
    pipeline_prio.fit(x_train, y_prio_train)

    pred_tom = pipeline_tom.predict(x_test)
    pred_prio = pipeline_prio.predict(x_test)

    metricas_tom = _metricas_alvo(
        y_true=y_tom_test, y_pred=pred_tom, labels=list(CLASSES_TOM)
    )
    metricas_prio = _metricas_alvo(
        y_true=y_prio_test, y_pred=pred_prio, labels=list(CLASSES_PRIORIDADE)
    )

    metadata = {
        "problem_type": "dual_text_classification",
        "tema_academico": "Relacoes Internacionais e Exteriores",
        "targets": {
            "tom_diplomatico": list(CLASSES_TOM),
            "prioridade_diplomatica": list(CLASSES_PRIORIDADE),
        },
        "pipeline_config": {
            "tom_diplomatico": {
                "ngram_range": [1, 2],
                "min_df": 2,
                "max_df": 0.95,
                "logreg_C": 2.0,
            },
            "prioridade_diplomatica": {
                "ngram_range": [1, 2],
                "min_df": 1,
                "max_df": 0.98,
                "logreg_C": 1.4,
            },
        },
        "random_state": random_state,
        "test_size": test_size,
        "estratificacao": nome_estrato,
    }

    classificador = ClassificadorDiplomatico(
        pipeline_tom=pipeline_tom,
        pipeline_prioridade=pipeline_prio,
        metadata=metadata,
    )

    relatorio_treino = {
        "dataset": relatorio_dataset,
        "split": {
            "estratificacao": nome_estrato,
            "linhas_treino": int(len(x_train)),
            "linhas_teste": int(len(x_test)),
        },
        "tom_diplomatico": metricas_tom,
        "prioridade_diplomatica": metricas_prio,
    }
    return classificador, relatorio_treino


def salvar_relatorio_metricas(relatorio: Dict[str, Any], caminho_saida: Path | str) -> None:
    caminho = Path(caminho_saida)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as arquivo:
        json.dump(relatorio, arquivo, ensure_ascii=False, indent=2)


def prever_texto(texto: str, caminho_modelo: Path | str) -> Dict[str, Any]:
    classificador = ClassificadorDiplomatico.carregar(caminho_modelo)
    return classificador.prever(texto)


# Alias para manter compatibilidade de imports antigos.
AnalisadorDiscursoPolitico = ClassificadorDiplomatico

