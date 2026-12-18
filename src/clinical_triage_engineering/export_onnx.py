"""Exporta o pipeline treinado para ONNX e valida a paridade com o sklearn.

Uso:  uv run python -m clinical_triage_engineering.export_onnx
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import StringTensorType
from sklearn.pipeline import Pipeline

from clinical_triage_engineering.data import TEXT_COL, load_processed
from clinical_triage_engineering.train import MODELS_DIR

# Equivalente ao padrão do sklearn (\b\w\w+\b) para texto ASCII. Sem isto, o
# skl2onnx usa uma regex que aceita tokens de 1 letra e altera os bigramas.
TOKEN_REGEX = "[a-zA-Z0-9_][a-zA-Z0-9_]+"
MIN_AGREEMENT = 0.99
# Concordância de classe sozinha esconde erros de conversão; a probabilidade não.
MAX_PROBABILITY_DIFF = 1e-4


def convert(model: Pipeline) -> bytes:
    """Converte o pipeline inteiro: a entrada do ONNX é o texto cru."""
    options = {
        id(model["tfidf"]): {"tokenexp": TOKEN_REGEX},
        id(model["clf"]): {"zipmap": False},  # probabilidades como matriz, não lista de dicts
    }
    onnx_model = to_onnx(model, initial_types=[("text", StringTensorType([None, 1]))], options=options)
    return onnx_model.SerializeToString()


def predict_onnx(session: ort.InferenceSession, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    labels, probabilities = session.run(None, {"text": np.array(texts, dtype=object).reshape(-1, 1)})
    return labels, probabilities


def check_parity(model: Pipeline, session: ort.InferenceSession, texts: list[str]) -> dict:
    labels, probabilities = predict_onnx(session, texts)
    diff = np.abs(model.predict_proba(texts) - probabilities).max(axis=1)
    return {
        "n_texts": len(texts),
        "label_agreement": float((model.predict(texts) == labels).mean()),
        "max_probability_diff": float(diff.max()),
        "texts_with_diff_above_1e-3": int((diff > 1e-3).sum()),
    }


def main(models_dir: Path = MODELS_DIR) -> dict:
    model = joblib.load(models_dir / "model.joblib")
    content = convert(model)
    session = ort.InferenceSession(content, providers=["CPUExecutionProvider"])

    _, test = load_processed()
    parity = check_parity(model, session, test[TEXT_COL].tolist())
    print(json.dumps(parity, indent=2))
    if parity["label_agreement"] < MIN_AGREEMENT or parity["max_probability_diff"] > MAX_PROBABILITY_DIFF:
        raise SystemExit("ONNX diverge do sklearn: modelo nao foi salvo.")

    (models_dir / "model.onnx").write_bytes(content)
    (models_dir / "onnx_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    for name in ("model.joblib", "model.onnx"):
        print(f"{name}: {(models_dir / name).stat().st_size / 1024:.0f} KB")
    return parity


if __name__ == "__main__":
    main()
