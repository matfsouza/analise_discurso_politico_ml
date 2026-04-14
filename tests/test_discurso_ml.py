from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.discurso_ml import (
    carregar_dataset,
    preprocessar_texto,
    treinar_modelos,
    validar_dataset,
)


def _dataset_teste() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "texto": [
                "Paises assinaram acordo de cooperacao em energia limpa.",
                "Delegacoes abriram canal diplomatico para reduzir tensoes.",
                "Missao humanitaria recebeu apoio conjunto de varios paises.",
                "Governo criticou sancoes e ameacou romper negociacoes.",
                "Embaixador acusou o bloco rival de violar tratado.",
                "Pronunciamento anunciou resposta dura a provocacoes militares.",
                "Comissao apresentou relatorio tecnico sem posicionamento politico.",
                "Ministerio divulgou agenda de reunioes bilaterais da semana.",
                "Documento oficial descreve etapas do processo de mediacao.",
                "Reuniao regional aprovou fundo de reconstrucao com apoio multilateral.",
                "Lideres trocaram notas de protesto e elevaram retorica contra o rival.",
                "Nota tecnica informou status do acordo sem alterar estrategia externa.",
            ],
            "tom_diplomatico": [
                "cooperativo",
                "cooperativo",
                "cooperativo",
                "confrontacional",
                "confrontacional",
                "confrontacional",
                "neutro",
                "neutro",
                "neutro",
                "cooperativo",
                "confrontacional",
                "neutro",
            ],
            "prioridade_diplomatica": [
                "alta",
                "media",
                "alta",
                "alta",
                "media",
                "alta",
                "baixa",
                "baixa",
                "media",
                "alta",
                "alta",
                "baixa",
            ],
        }
    )


def test_preprocessamento_remove_ruido() -> None:
    texto = "O governo, e a diplomacia, anunciaram: acordo em 2026!"
    processado = preprocessar_texto(texto)
    assert "governo" in processado
    assert "acordo" in processado
    assert "," not in processado
    assert "2026" not in processado


def test_validacao_detecta_rotulo_invalido() -> None:
    df = _dataset_teste()
    df.loc[0, "tom_diplomatico"] = "agressivo"
    with pytest.raises(ValueError):
        validar_dataset(df)


def test_treino_gera_modelo_funcional() -> None:
    df = _dataset_teste()
    classificador, relatorio = treinar_modelos(df, random_state=42, test_size=0.25)
    resultado = classificador.prever("O bloco anunciou nova rodada de cooperacao economica.")

    assert resultado["tom_diplomatico"] in {"cooperativo", "confrontacional", "neutro"}
    assert resultado["prioridade_diplomatica"] in {"baixa", "media", "alta"}
    assert 0.0 <= resultado["confianca_tom"] <= 1.0
    assert 0.0 <= resultado["confianca_prioridade"] <= 1.0
    assert "tom_diplomatico" in relatorio
    assert "prioridade_diplomatica" in relatorio


def test_carregamento_csv_com_separador_ponto_virgula() -> None:
    caminho = Path(__file__).resolve().parent / "_tmp_dataset.csv"
    try:
        caminho.write_text(
            "texto;tom_diplomatico;prioridade_diplomatica\n"
            "Comunicado conjunto sobre comercio;cooperativo;media\n",
            encoding="utf-8",
        )
        df = carregar_dataset(caminho)
        assert list(df.columns) == ["texto", "tom_diplomatico", "prioridade_diplomatica"]
    finally:
        if caminho.exists():
            caminho.unlink()


def test_inferencia_confrontacional_em_frases_ineditas() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    df = carregar_dataset(base_dir / "data" / "discursos_politicos.csv")
    classificador, _ = treinar_modelos(df=df, random_state=42, test_size=0.2)

    frases = [
        "O governo condenou duramente as sancoes impostas e afirmou que respondera com medidas estrategicas diante da escalada da crise.",
        "O pais acusa potencias estrangeiras de interferencia e ameaca rever sua participacao em acordos multilaterais.",
        "A chancelaria classificou a movimentacao militar na fronteira como provocacao inaceitavel e exigiu resposta dos organismos internacionais.",
    ]
    for texto in frases:
        resultado = classificador.prever(texto)
        assert resultado["tom_diplomatico"] == "confrontacional"
