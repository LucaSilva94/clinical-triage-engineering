# Clinical Triage Engineering

Classificador de textos médicos para triagem por condição clínica. Tech Challenge da Fase 3 (Pós Tech MLET).

## Como executar o modelo

Pré-requisito: [uv](https://docs.astral.sh/uv/). Os modelos não são versionados, então gere-os na primeira vez:

```bash
uv sync
uv run python -m clinical_triage_engineering.data         # limpa os dados
uv run python -m clinical_triage_engineering.train        # treina e avalia
uv run python -m clinical_triage_engineering.export_onnx  # converte para ONNX e valida
```

Para testar com um texto (em inglês, o idioma do treino):

```bash
uv run python -m clinical_triage_engineering.predict "Recurrent seizures and severe headache after a cerebral lesion."
```

Sem o texto, o comando abre um modo interativo.

## Dataset

Usamos o [Medical Abstracts TC Corpus](https://github.com/sebischair/Medical-Abstracts-TC-Corpus), sugerido no enunciado. Ele não tem rótulo de urgência. Por orientação do professor, o modelo prevê a **condição médica**, o rótulo original do dataset:

| Label | Condição | Treino (após limpeza) |
|---|---|---|
| 1 | Neoplasias | 26,5% |
| 2 | Doenças do sistema digestivo | 8,4% |
| 3 | Doenças do sistema nervoso | 12,5% |
| 4 | Doenças cardiovasculares | 23,5% |
| 5 | Condições patológicas gerais | 29,1% |

### Limpeza

No dataset original, 2.929 textos aparecem repetidos com labels diferentes, inclusive entre treino e teste. Como cada texto recebe uma única classe, removemos esses casos.

| | Treino | Teste |
|---|---|---|
| Original | 11.550 | 2.888 |
| Após a limpeza | 6.607 | 1.691 |

## Modelo

TF-IDF (palavras isoladas, sem stopwords) + Regressão Logística com pesos balanceados por classe.

Comparação com validação cruzada de 5 folds, usando só o treino:

| Modelo | F1 macro | Acurácia |
|---|---|---|
| Sempre a classe mais comum | 0,090 | 29,1% |
| Random Forest | 0,756 | 76,9% |
| **Regressão Logística** | **0,787** | **79,7%** |
| LinearSVC | 0,789 | 80,1% |

O LinearSVC ficou praticamente empatado, mas não fornece probabilidades, que permitem enviar os casos de baixa confiança para revisão humana.

Resultado no teste: **F1 macro de 0,805** e acurácia de 80,5%.

| Condição | Precisão | Recall | F1 |
|---|---|---|---|
| Neoplasias | 0,88 | 0,86 | 0,87 |
| Sistema digestivo | 0,78 | 0,87 | 0,82 |
| Sistema nervoso | 0,73 | 0,79 | 0,76 |
| Cardiovasculares | 0,88 | 0,86 | 0,87 |
| Condições gerais | 0,73 | 0,70 | 0,71 |

## Otimização de latência (ONNX)

O pipeline inteiro, do texto às probabilidades, foi convertido para ONNX Runtime. Nos 1.691 textos de teste, as classes são idênticas às do scikit-learn e as probabilidades diferem em no máximo 0,0000002. A exportação falha se essa diferença passar de 0,0001.

| Cenário | Medida | scikit-learn | ONNX |
|---|---|---|---|
| 1 texto | p50 | 0,59 ms | **0,14 ms** |
| | p95 | 0,92 ms | **0,22 ms** |
| | p99 | 1,15 ms | **0,32 ms** |
| Lote de 32 | p50 | 4,47 ms | 3,93 ms |

Com 1 texto por vez, o ONNX foi **4,3x mais rápido** no p50. No lote de 32 a diferença é pequena e variou entre rodadas.

Metodologia: só o modelo, sem HTTP; CPU com 1 thread; aquecimento de 100 chamadas; 10 rodadas com ordem alternada, somando 5.000 chamadas com 1 texto e 300 com lote. Os números dependem da máquina. Para repetir:

```bash
uv run python benchmarks/benchmark_latency.py
```

**Decisão de projeto:** a primeira versão usava pares de palavras e `sublinear_tf`, que o `skl2onnx` converte de forma diferente do scikit-learn. As classes coincidiam em 99,4% dos textos, mas as probabilidades divergiam em até 0,07. Removemos as duas opções, e o F1 na validação cruzada foi de 0,792 para 0,787.

## API e Docker

API REST (FastAPI) que serve o modelo ONNX em tempo real. O modelo é carregado uma única vez na inicialização; sem `models/model.onnx`, a API não sobe.

| Endpoint | Descrição |
|---|---|
| `POST /predict` | Recebe `{"texto": "..."}` e retorna a condição, as probabilidades e a versão do modelo. Texto vazio retorna 422. |
| `GET /` | Descrição da API e dos endpoints. |
| `GET /health` | Status e versão do modelo. |
| `GET /docs` | Documentação interativa (Swagger). |

Rodar localmente, sem Docker:

```bash
uv run uvicorn clinical_triage_engineering.api:app
```

Com Docker (gere o modelo antes, ver [Como executar o modelo](#como-executar-o-modelo), pois ele é copiado para a imagem):

```bash
docker build -t clinical-triage-api .
docker run --rm -p 8000:8000 clinical-triage-api
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"texto": "Acute myocardial infarction with ST elevation."}'
```

```json
{"label": 4, "condicao": "cardiovascular diseases",
 "probabilidades": {"neoplasms": 0.0232, "digestive system diseases": 0.0328, "nervous system diseases": 0.0378,
                    "cardiovascular diseases": 0.7915, "general pathological conditions": 0.1147},
 "versao_modelo": "20261220T233341Z"}
```

As dependências de treino (scikit-learn, skl2onnx, pandas...) ficam no grupo `train` do `pyproject.toml`. O `uv sync` instala tudo, mas a imagem instala só o necessário para a inferência (FastAPI, uvicorn, ONNX Runtime). A imagem roda com usuário não-root e tem `HEALTHCHECK` no `/health`.

### Baseline de latência da API

Latência ponta a ponta (HTTP + validação + inferência) com a API no container: 2.000 requisições sequenciais com 1 texto, conexão reaproveitada, após 100 de aquecimento.

| p50 | p95 | p99 |
|---|---|---|
| 0,58 ms | 1,02 ms | 1,77 ms |

Os números dependem da máquina. Para repetir, com o container rodando:

```bash
uv run python benchmarks/benchmark_api.py http://localhost:8000
```

## Testes

```bash
uv run pytest
```

Os testes não dependem de `models/`: treinam um modelo pequeno (100 textos por classe), exportam para ONNX num diretório temporário e testam a API com ele. Cobrem a limpeza dos dados, o treino, a paridade sklearn vs ONNX, o `/health`, o `/predict` (válido e payloads inválidos, que retornam 422), a API recusando subir sem modelo e os comandos de terminal (`main()` de limpeza, exportação e predição). O relatório de cobertura sai junto com o `pytest` (88% hoje).

## Limitações

- O modelo prevê a área da doença, **não a urgência** do caso.
- Os textos de treino são resumos de artigos científicos em inglês. Laudos reais ou textos em português não foram avaliados.
- O modelo sempre escolhe uma das 5 classes, mesmo para textos que não são médicos.
- A limpeza também removeu textos ambíguos do teste, então o resultado não é comparável a publicações que usam o dataset original.
- "Condições gerais" é a classe mais fraca, por ser uma categoria genérica.
