from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from src.discurso_ml import (
    carregar_dataset,
    salvar_relatorio_metricas,
    treinar_modelos,
)


def _imprimir_classification_report(relatorio_alvo: Dict[str, Any]) -> None:
    report = relatorio_alvo["classification_report"]
    linhas = []
    for classe, valores in report.items():
        if not isinstance(valores, dict):
            continue
        linhas.append(
            {
                "classe": classe,
                "precision": round(float(valores.get("precision", 0.0)), 3),
                "recall": round(float(valores.get("recall", 0.0)), 3),
                "f1-score": round(float(valores.get("f1-score", 0.0)), 3),
                "support": int(valores.get("support", 0)),
            }
        )
    print(pd.DataFrame(linhas).to_string(index=False))


def _imprimir_matriz_confusao(relatorio_alvo: Dict[str, Any]) -> None:
    labels = relatorio_alvo["confusion_matrix_labels"]
    matriz = relatorio_alvo["confusion_matrix"]
    tabela = pd.DataFrame(matriz, index=labels, columns=labels)
    print(tabela.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Treino de classificador diplomatico para relacoes internacionais."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/discursos_politicos.csv",
        help="Caminho para o CSV com colunas: texto,tom_diplomatico,prioridade_diplomatica",
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default="models/modelo_discurso.pkl",
        help="Caminho de saida para o arquivo pickle do modelo.",
    )
    parser.add_argument(
        "--metricas",
        type=str,
        default="models/metricas_treino.json",
        help="Caminho de saida para o relatorio de metricas em JSON.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Proporcao do conjunto de teste (0.1 a 0.5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Seed fixa para reproducibilidade.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    caminho_dataset = (base_dir / args.dataset).resolve()
    caminho_modelo = (base_dir / args.modelo).resolve()
    caminho_metricas = (base_dir / args.metricas).resolve()

    if args.test_size <= 0.0 or args.test_size >= 1.0:
        raise ValueError("--test-size deve estar entre 0 e 1.")

    print("Iniciando treino...")
    print(f"Dataset: {caminho_dataset}")
    print(f"Modelo de saida: {caminho_modelo}")
    print(f"Metricas de saida: {caminho_metricas}")

    df = carregar_dataset(caminho_dataset)
    classificador, relatorio = treinar_modelos(
        df=df,
        random_state=args.random_state,
        test_size=args.test_size,
    )
    classificador.salvar(caminho_modelo)
    salvar_relatorio_metricas(relatorio=relatorio, caminho_saida=caminho_metricas)

    print("\nResumo do dataset:")
    print(pd.Series(relatorio["dataset"]["distribuicao_tom_diplomatico"]).to_string())
    print(pd.Series(relatorio["dataset"]["distribuicao_prioridade_diplomatica"]).to_string())
    print(f"Estrategia de estratificacao: {relatorio['split']['estratificacao']}")
    print("\nConfiguracao de pipeline:")
    print(pd.Series(classificador.metadata["pipeline_config"]["tom_diplomatico"]).to_string())
    print(pd.Series(classificador.metadata["pipeline_config"]["prioridade_diplomatica"]).to_string())

    print("\n[Tom Diplomatico]")
    print(f"Accuracy: {relatorio['tom_diplomatico']['accuracy']:.4f}")
    _imprimir_classification_report(relatorio["tom_diplomatico"])
    print("Matriz de confusao:")
    _imprimir_matriz_confusao(relatorio["tom_diplomatico"])

    print("\n[Prioridade Diplomatica]")
    print(f"Accuracy: {relatorio['prioridade_diplomatica']['accuracy']:.4f}")
    _imprimir_classification_report(relatorio["prioridade_diplomatica"])
    print("Matriz de confusao:")
    _imprimir_matriz_confusao(relatorio["prioridade_diplomatica"])

    print("\nTreino finalizado com sucesso.")


if __name__ == "__main__":
    main()
