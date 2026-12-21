"""API REST de inferência em tempo real com o modelo ONNX.

Uso:  uv run uvicorn clinical_triage_engineering.api:app
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from time import perf_counter

import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel, Field

from clinical_triage_engineering.paths import MODELS_DIR
from clinical_triage_engineering.predict import load_label_names, predict_onnx

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("clinical_triage_engineering.api")

# carregado uma única vez no lifespan
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODELS_DIR / "model.onnx"
    if not model_path.exists():
        raise RuntimeError(
            "models/model.onnx nao existe: rode a limpeza, o treino e a exportacao antes (ver README)."
        )
    state["session"] = ort.InferenceSession(
        model_path, providers=["CPUExecutionProvider"]
    )
    state["names"] = load_label_names()
    state["version"] = json.loads(
        (MODELS_DIR / "model.json").read_text(encoding="utf-8")
    )["version"]
    logger.info("modelo carregado versao=%s", state["version"])
    yield
    state.clear()


app = FastAPI(
    title="Clinical Triage API",
    description="Classifica textos médicos por condição clínica.",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    texto: str = Field(min_length=1, description="Texto médico em inglês.")

    model_config = {"str_strip_whitespace": True}


class PredictResponse(BaseModel):
    label: int
    condicao: str
    probabilidades: dict[str, float]
    versao_modelo: str


@app.get("/")
def index() -> dict:
    """Descrição da API e dos endpoints."""
    return {
        "nome": app.title,
        "descricao": app.description,
        "versao_modelo": state["version"],
        "endpoints": {
            "POST /predict": "Classifica um texto médico em inglês: {'texto': '...'}",
            "GET /health": "Status da API e versão do modelo",
            "GET /docs": "Documentação interativa (Swagger)",
        },
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "versao_modelo": state["version"]}


# `def` (e não `async def`): a inferência é CPU e roda no threadpool sem bloquear o event loop
@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    start = perf_counter()
    labels, probabilities = predict_onnx(state["session"], [request.texto])
    label = int(labels[0])
    names = state["names"]
    probs = {name: round(float(p), 4) for name, p in zip(names, probabilities[0])}
    # o texto não é logado (dado médico)
    logger.info(
        "predict label=%d confianca=%.3f latencia_ms=%.2f",
        label,
        probabilities[0][label - 1],
        (perf_counter() - start) * 1000,
    )
    return PredictResponse(
        label=label,
        condicao=names[label - 1],
        probabilidades=probs,
        versao_modelo=state["version"],
    )
