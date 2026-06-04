# Classificador Diplomatico com Machine Learning

Projeto academico da disciplina **Novas Tecnologias** para o tema da turma:
**Ciencias Politicas (Relacoes Internacionais e Exteriores)**.

## 1) Problema e relevancia

Analistas e estudantes frequentemente precisam ler muitos comunicados internacionais
em pouco tempo. O problema pratico deste projeto e:

**classificar automaticamente o tom diplomatico e a prioridade diplomatica de textos institucionais.**

Isso apoia triagem inicial de documentos, monitoramento de crise e organizacao de analise.

## 2) Objetivo geral

Construir uma aplicacao de NLP + machine learning em Python capaz de classificar:

1. `tom_diplomatico`: `cooperativo`, `confrontacional`, `neutro`
2. `prioridade_diplomatica`: `baixa`, `media`, `alta`

## 3) Escolha de modelagem

Foi adotada a **abordagem A (duas saidas classificatorias)** por ser mais aderente ao
contexto de relacoes exteriores:

- um comunicado pode ter tom cooperativo e ainda ser de alta prioridade (ex.: crise humanitaria);
- um texto pode ser confrontacional e de baixa prioridade (ex.: nota de protesto pontual).

Essa separacao melhora utilidade analitica sem adicionar complexidade desnecessaria.

## 4) Arquitetura do sistema

Cada alvo usa um pipeline proprio do scikit-learn:

`texto` -> `TfidfVectorizer` -> `LogisticRegression`

- Pipeline 1: `tom_diplomatico`
- Pipeline 2: `prioridade_diplomatica`

Decisoes tecnicas:

- `class_weight="balanced"` para reduzir viess de classe.
- `random_state` fixo para reproducibilidade.
- split treino/teste com estratificacao automatica.
- validacao de artefato salvo para impedir carregar modelo antigo/incompativel.
- `ngram_range=(1,2)` no TF-IDF para captar termos e expressoes curtas.
- ajuste de `min_df` por alvo (`tom_diplomatico` mais restritivo que `prioridade_diplomatica`).

## 5) Fluxo de dados

1. Leitura do CSV com deteccao de separador.
2. Validacao de colunas obrigatorias.
3. Limpeza:
   - lowercase
   - remocao de ruido (URLs e caracteres nao textuais)
   - remocao de stopwords basicas
4. Validacao de labels e distribuicao de classes.
5. Treino e avaliacao.
6. Salvamento:
   - `models/modelo_discurso.pkl`
   - `models/metricas_treino.json`
7. Inferencia via terminal.

Observacao de rastreabilidade:

- O dataset base foi construido por script deterministico em `scripts/gerar_dataset_base.py`
  para facilitar reproducao em laboratorio.
- O gerador combina atores, contextos e formulacoes variadas para reduzir dependencia
  de templates rigidos.

## 6) Bibliotecas e papel de cada uma

- `pandas`: leitura, tratamento e diagnostico do dataset.
- `scikit-learn`: vetorizacao TF-IDF, modelos Logistic Regression, metricas e split.
- `streamlit`: interface web para demonstracao visual do classificador.
- `pytest`: testes unitarios.

## 7) Estrutura de pastas

```text
analise_discurso_politico_ml/
  data/
    discursos_politicos.csv
  models/
  scripts/
    debug_dataset.py
    gerar_dataset_base.py
  src/
    __init__.py
    discurso_ml.py
  tests/
    test_discurso_ml.py
  app.py
  pytest.ini
  terminal.py
  treinar.py
  requirements.txt
  README.md
```

## 8) Instalacao (Windows)

```powershell
cd C:\Users\maxom\Documents\Playground\python\analise_discurso_politico_ml
python -m pip install -r requirements.txt
```

## 9) Treino

```powershell
python treinar.py
```

Opcional: regenerar dataset base antes do treino:

```powershell
python scripts/gerar_dataset_base.py
```

Comandos opcionais:

```powershell
python treinar.py --dataset data/discursos_politicos.csv --modelo models/modelo_discurso.pkl --metricas models/metricas_treino.json --test-size 0.25 --random-state 42
```

## 10) Debug do dataset

```powershell
python scripts/debug_dataset.py
```

Esse script valida:

- separador
- colunas obrigatorias
- nulos
- duplicados
- distribuicao de classes
- alertas de desbalanceamento

## 11) Execucao no terminal

```powershell
python terminal.py
```

O usuario digita um texto e recebe:

- `tom_diplomatico`
- `prioridade_diplomatica`
- confiancas de cada previsao

## Interface Web

Para executar a interface visual:

```bash
streamlit run app.py
```

No Windows, usando o ambiente virtual do projeto:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Antes de abrir a interface, treine o modelo:

```powershell
python treinar.py
```

## 12) Testes

```powershell
python -m pytest -q
```

Cobertura atual:

- preprocessamento
- validacao de labels
- treino e inferencia basicos
- leitura de CSV com separador alternativo

## 13) Requisitos sugeridos

### Funcionais

- RF01: Ler CSV com colunas `texto`, `tom_diplomatico`, `prioridade_diplomatica`.
- RF02: Treinar dois classificadores com TF-IDF + Logistic Regression.
- RF03: Exibir accuracy, classification report e matriz de confusao.
- RF04: Salvar e carregar modelo com verificacao de versao do artefato.
- RF05: Permitir inferencia por terminal para novos textos.
- RF06: Validar qualidade minima do dataset antes do treino.

### Nao funcionais

- RNF01: Reproducibilidade via `random_state` fixo.
- RNF02: Codigo legivel e modular.
- RNF03: Dependencias reduzidas e populares.
- RNF04: Mensagens de erro claras.
- RNF05: Rastreabilidade por relatorio JSON de metricas.

## 14) Escopo sugerido

Escopo minimo (MVP):

- dataset curado e rotulado (base semi-sintetica reproduzivel)
- treino supervisionado
- avaliacao basica
- CLI funcional

Fora do escopo deste MVP:

- deploy web
- aprendizado continuo online
- extracao automatica de dados de APIs oficiais

## 15) Metodologia sugerida

Fluxo incremental em 5 etapas:

1. Levantamento de requisitos e problema.
2. Curadoria e rotulagem inicial do dataset.
3. Implementacao da pipeline de NLP + ML.
4. Validacao tecnica com metricas e testes.
5. Documentacao para relatorio e demonstracao em video.

## 16) Etica, vies e rastreabilidade

- O modelo depende da qualidade dos rotulos e das regras usadas para gerar a base.
- Base semi-sintetica pode induzir padroes simplificados de linguagem.
- Predicao nao substitui analise humana em diplomacia real.
- Base gerada por templates tende a elevar desempenho em frases muito parecidas ao treino.
- Para rastreabilidade, o treino salva metricas e configuracoes no JSON.
- Toda alteracao de dados/labels deve ser registrada na documentacao do projeto.

## 17) Limitacoes

- Dataset atual e semi-sintetico (gerado por templates), util para MVP academico mas
  insuficiente para uso real sem coleta de dados autenticos.
- Modelo bag-of-words (TF-IDF) nao captura contexto profundo como modelos transformers.
- Pode haver queda de desempenho em textos muito longos ou muito tecnicos.

## 18) Proximos passos

1. Expandir base com fontes publicas (discursos da ONU, ministerios e comunicados oficiais).
2. Revisar rotulos com mais de um avaliador para reduzir vies.
3. Comparar Logistic Regression com SVM linear e modelos de linguagem.
4. Criar dashboard para monitoramento por periodo e regiao.

## 19) Resumo academico curto (reaproveitavel)

Este trabalho apresenta um classificador de comunicados diplomaticos no contexto de
Relacoes Internacionais e Exteriores. A solucao usa NLP com TF-IDF e machine learning
supervisionado com Logistic Regression em dois alvos: tom diplomatico e prioridade
diplomatica. O sistema inclui tratamento de dados, validacao de classes, avaliacao com
accuracy/classification report/matriz de confusao, persistencia de modelo e interface
de terminal para demonstracao. Os resultados sao reproduziveis por seed fixa e
rastreaveis por relatorio JSON de metricas.

## Como rodar o projeto

### 1. Entrar na pasta do projeto

```powershell
cd C:\Users\maxom\Documents\Playground\python\analise_discurso_politico_ml
```

### 2. Criar ambiente virtual, se ainda nao existir

```powershell
python -m venv .venv
```

### 3. Ativar o ambiente virtual

```powershell
.\.venv\Scripts\activate
```

Se preferir nao ativar o ambiente, use `.\.venv\Scripts\python.exe` no lugar de `python`
nos comandos abaixo.

### 4. Instalar dependencias

```powershell
python -m pip install -r requirements.txt
```

### 5. Gerar ou atualizar o dataset base

```powershell
python scripts\gerar_dataset_base.py
```

### 6. Validar o dataset

```powershell
python scripts\debug_dataset.py
```

### 7. Treinar o modelo

```powershell
python treinar.py
```

Esse comando gera ou atualiza:

- `models/modelo_discurso.pkl`
- `models/metricas_treino.json`

### 8. Executar no terminal

```powershell
python terminal.py
```

### 9. Executar a interface web

```powershell
streamlit run app.py
```

Ou, sem ativar o ambiente virtual:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Depois abra no navegador:

```text
http://localhost:8501
```

### 10. Rodar os testes

```powershell
python -m pytest -q
```

### Sequencia recomendada para apresentacao

```powershell
python scripts\debug_dataset.py
python treinar.py
streamlit run app.py
```
