from __future__ import annotations

import argparse
from pathlib import Path

from src.discurso_ml import (
    ClassificadorDiplomatico,
    carregar_dataset,
    salvar_relatorio_metricas,
    treinar_modelos,
)


def _treinar_automaticamente(caminho_dataset: Path, caminho_modelo: Path) -> ClassificadorDiplomatico:
    print("Modelo inexistente ou incompativel. Iniciando treino automatico...")
    df = carregar_dataset(caminho_dataset)
    classificador, relatorio = treinar_modelos(df=df, random_state=42, test_size=0.25)
    classificador.salvar(caminho_modelo)

    caminho_metricas = caminho_modelo.parent / "metricas_treino.json"
    salvar_relatorio_metricas(relatorio, caminho_metricas)
    print(f"Modelo salvo em: {caminho_modelo}")
    print(f"Metricas salvas em: {caminho_metricas}")
    print(f"Accuracy tom: {relatorio['tom_diplomatico']['accuracy']:.4f}")
    print(f"Accuracy prioridade: {relatorio['prioridade_diplomatica']['accuracy']:.4f}")
    return classificador


def _carregar_modelo(caminho_dataset: Path, caminho_modelo: Path) -> ClassificadorDiplomatico:
    try:
        return ClassificadorDiplomatico.carregar(caminho_modelo)
    except (FileNotFoundError, ValueError) as erro:
        print(f"Aviso: {erro}")
        return _treinar_automaticamente(caminho_dataset, caminho_modelo)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interface terminal para classificar tom e prioridade diplomatica."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/discursos_politicos.csv",
        help="Dataset CSV usado caso seja necessario treinar automaticamente.",
    )
    parser.add_argument(
        "--modelo",
        type=str,
        default="models/modelo_discurso.pkl",
        help="Modelo pickle treinado.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    caminho_dataset = (base_dir / args.dataset).resolve()
    caminho_modelo = (base_dir / args.modelo).resolve()

    classificador = _carregar_modelo(caminho_dataset=caminho_dataset, caminho_modelo=caminho_modelo)

    print("\nClassificador de Comunicados Diplomaticos")
    print("Tema: Relacoes Internacionais e Exteriores")
    print("Digite um texto para receber:")
    print("1. tom_diplomatico (cooperativo, confrontacional, neutro)")
    print("2. prioridade_diplomatica (baixa, media, alta)")
    print("Comando de saida: sair\n")

    while True:
        try:
            texto = input("Discurso/comunicado: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando terminal.")
            break

        if texto.lower() in {"sair", "exit", "quit"}:
            print("Encerrando terminal.")
            break
        if not texto:
            print("Entrada vazia. Digite um texto valido.")
            continue

        try:
            resultado = classificador.prever(texto)
            print(f"Tom diplomatico: {resultado['tom_diplomatico']}")
            print(
                "Confianca tom: "
                f"{resultado['confianca_tom'] * 100:.1f}%"
            )
            print(f"Prioridade diplomatica: {resultado['prioridade_diplomatica']}")
            print(
                "Confianca prioridade: "
                f"{resultado['confianca_prioridade'] * 100:.1f}%"
            )
            print("-" * 50)
        except Exception as erro:  # pragma: no cover - seguranca de runtime para demo
            print(f"Erro ao prever: {erro}")


if __name__ == "__main__":
    main()
