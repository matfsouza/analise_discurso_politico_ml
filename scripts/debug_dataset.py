from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.discurso_ml import (
    carregar_dataset,
    detectar_separador_csv,
    validar_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug e validacao do dataset CSV.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/discursos_politicos.csv",
        help="Caminho do CSV.",
    )
    parser.add_argument(
        "--min-por-classe",
        type=int,
        default=3,
        help="Minimo recomendado de amostras por classe.",
    )
    args = parser.parse_args()

    caminho_dataset = (BASE_DIR / args.dataset).resolve()

    print(f"Arquivo: {caminho_dataset}")
    separador = detectar_separador_csv(caminho_dataset)
    print(f"Separador detectado: {repr(separador)}")

    try:
        df = carregar_dataset(caminho_dataset, separador=separador)
        print(f"Total de linhas lidas: {len(df)}")
        print(f"Colunas: {list(df.columns)}")

        df_validado, relatorio = validar_dataset(df, min_por_classe=args.min_por_classe)
        print(f"Total de linhas apos validacao: {len(df_validado)}")
        print("\nNulos por coluna:")
        print(pd.Series(relatorio["nulos_por_coluna"]).to_string())
        print("\nDistribuicao de tom_diplomatico:")
        print(pd.Series(relatorio["distribuicao_tom_diplomatico"]).to_string())
        print("\nDistribuicao de prioridade_diplomatica:")
        print(pd.Series(relatorio["distribuicao_prioridade_diplomatica"]).to_string())
        print(f"\nDuplicados de texto: {relatorio['duplicados_texto']}")
        print(f"Desbalanceamento tom: {relatorio['desbalanceamento_tom']:.3f}")
        print(f"Desbalanceamento prioridade: {relatorio['desbalanceamento_prioridade']:.3f}")
        if relatorio["avisos"]:
            print("\nAvisos:")
            for aviso in relatorio["avisos"]:
                print(f"- {aviso}")
        else:
            print("\nSem avisos criticos de balanceamento.")
    except Exception as erro:
        print(f"Erro de validacao: {erro}")
        raise SystemExit(1) from erro


if __name__ == "__main__":
    main()
