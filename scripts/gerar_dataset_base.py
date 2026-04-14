from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

CLASSES_TOM = ("cooperativo", "confrontacional", "neutro")
CLASSES_PRIORIDADE = ("baixa", "media", "alta")
TARGET_POR_COMBINACAO = 55
SEED = 42

ATORES = [
    "A chancelaria",
    "O ministerio das relacoes exteriores",
    "A delegacao permanente",
    "O conselho de seguranca regional",
    "A missao diplomatica",
    "A representacao brasileira",
    "O bloco de paises aliados",
    "A presidencia",
    "A embaixada",
    "A comissao bilateral",
    "O grupo de mediacao",
    "A secretaria de assuntos internacionais",
    "O alto representante diplomatico",
    "A coalizao regional",
    "O corpo diplomatico",
]

CONTEXTOS = [
    "durante reuniao extraordinaria na ONU",
    "em nota oficial divulgada apos a cimeira",
    "no encerramento da conferencia ministerial",
    "em comunicado enviado aos parceiros do G20",
    "em reuniao de emergencia na fronteira",
    "no debate sobre seguranca energetica",
    "na mesa de negociacao sobre comercio",
    "durante consulta com organismos multilaterais",
    "em audiencia sobre migracao e refugiados",
    "na sessao do conselho de direitos humanos",
    "em encontro tecnico sobre defesa cibernetica",
    "na rodada diplomatica sobre cadeias logisticas",
    "em conversa com embaixadores da regiao",
    "durante entrevista coletiva internacional",
    "em documento apresentado ao parlamento",
]

ABERTURAS = [
    "diante de novas tensoes regionais",
    "apos semanas de tratativas diplomaticas",
    "em meio a pressao da opiniao publica internacional",
    "considerando o impacto sobre civis e infraestrutura",
    "sob monitoramento de observadores independentes",
    "com base em informacoes verificadas por missoes tecnicas",
    "em resposta a acontecimentos na fronteira",
    "apos consulta com aliados estrategicos",
    "com avaliacao preliminar da situacao humanitaria",
    "na esteira de debates sobre estabilidade regional",
]

ACOES_TOM: Dict[str, List[str]] = {
    "cooperativo": [
        "propôs um mecanismo conjunto de monitoramento para reduzir escaladas",
        "defendeu a retomada imediata do dialogo com mediacao internacional",
        "anunciou coordenacao humanitaria com paises vizinhos",
        "confirmou acordo de cooperacao tecnica em seguranca alimentar",
        "apresentou proposta de cessar-fogo com verificacao multilateral",
        "ofereceu canal diplomatico permanente para prevenir incidentes",
        "formalizou parceria para compartilhamento de inteligencia maritima",
        "articulou plano de reconstrucao com financiamento coletivo",
        "sinalizou apoio a uma agenda comum de estabilizacao regional",
        "reafirmou compromisso com negociacoes bilaterais e transparencia",
        "encaminhou minuta para harmonizar procedimentos consulares",
        "apoiou uma declaracao conjunta para proteger corredores humanitarios",
        "buscou convergencia entre blocos com interesses divergentes",
        "incentivou missao de observadores para restaurar confianca mutua",
        "pediu cooperacao ampla para mitigar impactos de sancoes sobre civis",
        "defendeu calendario progressivo de implementacao de acordos",
        "ampliou o intercambio de informacoes para respostas coordenadas",
        "propôs mesa trilateral para destravar pendencias historicas",
        "convocou especialistas para construir medidas de desescalada",
        "negociou protocolo de cooperação em fronteiras sensiveis",
    ],
    "confrontacional": [
        "condenou duramente as sancoes impostas e afirmou que respondera com medidas estrategicas",
        "acusou potencias estrangeiras de interferencia e ameacou rever sua participacao em acordos multilaterais",
        "classificou a movimentacao militar na fronteira como provocacao inaceitavel e exigiu resposta dos organismos internacionais",
        "declarou que retaliara comercialmente caso novas restricoes sejam aplicadas",
        "denunciou violacao de soberania e anunciou revisao imediata de compromissos diplomaticos",
        "formalizou nota de protesto e cobrou retratacao publica do pais rival",
        "rejeitou propostas de mediacao e elevou o tom contra o bloco adversario",
        "atribuiu a crise a acoes hostis de atores externos e cobrou sancoes reciprocas",
        "criticou a postura de aliados e ameaçou suspender cooperacoes estrategicas",
        "anunciou medidas de resposta proporcional a ofensivas recentes",
        "contestou legitimidade de resolucao internacional e prometeu reavaliar tratados",
        "acusou o governo vizinho de descumprir garantias pactuadas",
        "pressionou por embargo imediato a grupos armados apoiados no exterior",
        "afirmou que nao aceitara imposicoes e endurecera sua posicao nas negociacoes",
        "cobrou investigacao internacional sobre incidentes e responsabilizacao formal",
        "criticou de forma enfatica a presenca militar estrangeira na regiao",
        "protestou contra declaracoes consideradas ofensivas e desestabilizadoras",
        "ameaçou restringir canais diplomaticos caso haja nova provocacao",
        "sinalizou ruptura de entendimento politico se as exigencias nao forem atendidas",
        "tratou as medidas do parceiro como coercitivas e inaceitaveis",
    ],
    "neutro": [
        "publicou relatorio tecnico com dados consolidados do periodo",
        "informou o cronograma de reunioes bilaterais para o proximo trimestre",
        "detalhou procedimentos administrativos para cooperacao consular",
        "registrou em ata os pontos discutidos na sessao diplomatica",
        "divulgou nota metodologica sobre indicadores de comercio exterior",
        "apresentou panorama estatistico sobre fluxos migratorios",
        "descreveu etapas formais do processo de consulta multilateral",
        "encaminhou documento com atualizacao de protocolos de seguranca",
        "comunicou resultados preliminares de grupo tecnico intergovernamental",
        "listou agendas de trabalho sem manifestar preferencia politica",
        "compilou informacoes de diferentes agencias para analise posterior",
        "sintetizou contribuições recebidas na rodada de consultas",
        "explicou criterios de avaliacao usados no acompanhamento do acordo",
        "reportou status institucional das tratativas em curso",
        "confirmou apenas aspectos procedimentais da pauta externa",
        "apresentou boletim informativo sobre atividades da delegacao",
        "atualizou dados de monitoramento sem emitir juizo de valor",
        "disponibilizou nota explicativa sobre tramites diplomaticos",
        "resumiu pontos tecnicos tratados em reuniao de especialistas",
        "publicou calendario operacional das equipes envolvidas",
    ],
}

CLAUSULAS_PRIORIDADE: Dict[str, List[str]] = {
    "alta": [
        "com prioridade emergencial para resposta imediata",
        "diante de risco elevado de agravamento da crise",
        "em carater urgente para proteger civis",
        "com acionamento de protocolos de contingencia",
        "por envolver impacto direto sobre seguranca regional",
        "com necessidade de decisao no curto prazo",
        "em ritmo acelerado por causa da escalada recente",
        "com monitoramento continuo em tempo real",
        "por demandar coordenacao imediata entre governos",
        "com foco em evitar colapso humanitario local",
    ],
    "media": [
        "com implementacao faseada ao longo do semestre",
        "em etapa de negociacao tecnica entre as partes",
        "com acompanhamento regular de comites especializados",
        "em nivel intermediario de prioridade diplomatica",
        "com revisao periodica dos avancos previstos",
        "dentro de planejamento coordenado entre ministerios",
        "com consultas politicas programadas para os proximos meses",
        "em fluxo de trabalho institucional padronizado",
        "com avaliacao trimestral de riscos e oportunidades",
        "em sintonia com a agenda negociadora atual",
    ],
    "baixa": [
        "em pauta administrativa de rotina",
        "sem urgencia operacional neste momento",
        "como acao protocolar de acompanhamento",
        "com foco principalmente documental",
        "em atividade institucional de baixo risco",
        "em calendario regular de cooperacao",
        "com impacto limitado no curto prazo",
        "em continuidade de procedimentos ja estabelecidos",
        "como atualizacao informativa para as equipes",
        "em contexto de manutencao diplomatica ordinaria",
    ],
}

PADROES = [
    "{abertura}, {ator} {acao} {contexto}, {prioridade}.",
    "{ator} {acao} {contexto}; {prioridade}.",
    "Em pronunciamento recente, {ator} {acao} {contexto}, {prioridade}.",
    "{ator}, {contexto}, {acao} e manteve o posicionamento oficial, {prioridade}.",
    "{abertura}, {ator} informou que {acao} {contexto}, {prioridade}.",
    "{ator} declarou que {acao} {contexto} e reiterou compromisso institucional, {prioridade}.",
    "{contexto}, {ator} {acao}; no mesmo comunicado, reforcou a linha diplomatica, {prioridade}.",
    "{ator} apresentou avaliacao em que {acao} {contexto}, {prioridade}.",
]

EXEMPLOS_CURADOS = [
    {
        "texto": "O governo condenou duramente as sancoes impostas e afirmou que respondera com medidas estrategicas diante da escalada da crise.",
        "tom_diplomatico": "confrontacional",
        "prioridade_diplomatica": "alta",
    },
    {
        "texto": "O pais acusa potencias estrangeiras de interferencia e ameaca rever sua participacao em acordos multilaterais.",
        "tom_diplomatico": "confrontacional",
        "prioridade_diplomatica": "media",
    },
    {
        "texto": "A chancelaria classificou a movimentacao militar na fronteira como provocacao inaceitavel e exigiu resposta dos organismos internacionais.",
        "tom_diplomatico": "confrontacional",
        "prioridade_diplomatica": "alta",
    },
    {
        "texto": "Delegacoes concordaram em ampliar o intercambio de dados sobre ajuda humanitaria para reduzir atritos na fronteira.",
        "tom_diplomatico": "cooperativo",
        "prioridade_diplomatica": "alta",
    },
    {
        "texto": "A secretaria publicou boletim tecnico com o resumo das reunioes sem recomendar mudancas na estrategia externa.",
        "tom_diplomatico": "neutro",
        "prioridade_diplomatica": "baixa",
    },
]


def _montar_frase(rng: random.Random, tom: str, prioridade: str) -> str:
    dados = {
        "ator": rng.choice(ATORES),
        "contexto": rng.choice(CONTEXTOS),
        "abertura": rng.choice(ABERTURAS),
        "acao": rng.choice(ACOES_TOM[tom]),
        "prioridade": rng.choice(CLAUSULAS_PRIORIDADE[prioridade]),
    }
    frase = rng.choice(PADROES).format(**dados)
    return " ".join(frase.split())


def _contagens(df: pd.DataFrame) -> Dict[Tuple[str, str], int]:
    serie = df.groupby(["tom_diplomatico", "prioridade_diplomatica"]).size()
    return {(tom, prio): int(serie.get((tom, prio), 0)) for tom in CLASSES_TOM for prio in CLASSES_PRIORIDADE}


def gerar_dataset(seed: int = SEED, target_por_combinacao: int = TARGET_POR_COMBINACAO) -> pd.DataFrame:
    rng = random.Random(seed)
    linhas: List[Dict[str, str]] = []
    textos_vistos: Set[str] = set()

    for item in EXEMPLOS_CURADOS:
        texto = " ".join(item["texto"].strip().split())
        if texto not in textos_vistos:
            linhas.append(
                {
                    "texto": texto,
                    "tom_diplomatico": item["tom_diplomatico"],
                    "prioridade_diplomatica": item["prioridade_diplomatica"],
                }
            )
            textos_vistos.add(texto)

    df = pd.DataFrame(linhas)
    contagem = _contagens(df)

    for tom in CLASSES_TOM:
        for prioridade in CLASSES_PRIORIDADE:
            chave = (tom, prioridade)
            tentativas = 0
            while contagem[chave] < target_por_combinacao:
                texto = _montar_frase(rng=rng, tom=tom, prioridade=prioridade)
                tentativas += 1
                if texto in textos_vistos:
                    if tentativas > 10000:
                        raise RuntimeError(
                            f"Nao foi possivel gerar mais textos unicos para {chave}."
                        )
                    continue

                linhas.append(
                    {
                        "texto": texto,
                        "tom_diplomatico": tom,
                        "prioridade_diplomatica": prioridade,
                    }
                )
                textos_vistos.add(texto)
                contagem[chave] += 1

    df_saida = pd.DataFrame(linhas)
    df_saida = df_saida.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df_saida


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    caminho_saida = base_dir / "data" / "discursos_politicos.csv"

    df = gerar_dataset()
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho_saida, index=False, encoding="utf-8")

    print(f"Dataset gerado em: {caminho_saida}")
    print(f"Total de linhas: {len(df)}")
    print("Distribuicao por tom:")
    print(df["tom_diplomatico"].value_counts().to_string())
    print("Distribuicao por prioridade:")
    print(df["prioridade_diplomatica"].value_counts().to_string())


if __name__ == "__main__":
    main()
