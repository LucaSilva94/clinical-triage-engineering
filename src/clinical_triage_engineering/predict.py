"""Classifica textos pelo terminal com o modelo ONNX.

Uso:
    uv run python -m clinical_triage_engineering.predict "Acute myocardial infarction..."
    uv run python -m clinical_triage_engineering.predict        # modo interativo
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from clinical_triage_engineering.paths import MODELS_DIR, RAW_DIR


def predict_onnx(session: ort.InferenceSession, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    labels, probabilities = session.run(None, {"text": np.array(texts, dtype=object).reshape(-1, 1)})
    return labels, probabilities


def load_label_names(path: Path = RAW_DIR / "medical_tc_labels.csv") -> list[str]:
    """Nomes das condições na ordem crescente das labels (1 a 5), a mesma das colunas de probabilidade."""
    with path.open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["condition_label"]))
    return [row["condition_name"] for row in rows]


def main() -> None:
    model_path = MODELS_DIR / "model.onnx"
    if not model_path.exists():
        raise SystemExit("models/model.onnx nao existe: rode a limpeza, o treino e a exportacao antes (ver README).")
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    names = load_label_names()

    def show(text: str) -> None:
        _, probabilities = predict_onnx(session, [text])
        for probability, name in sorted(zip(probabilities[0], names), reverse=True):
            print(f"  {probability:6.1%}  {name}")

    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return

    print("Digite um texto medico em ingles (Enter vazio para sair).")
    while text := input("\n> ").strip():
        show(text)


if __name__ == "__main__":
    main()
