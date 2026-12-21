from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
import pandas as pd

from clinical_triage_engineering.data import LABEL_COL, TEXT_COL, clean
from clinical_triage_engineering.export_onnx import MAX_PROBABILITY_DIFF, MIN_AGREEMENT, check_parity
from clinical_triage_engineering.predict import load_label_names


def test_clean_remove_ambiguos_duplicatas_e_vazamento():
    train = pd.DataFrame(
        {
            TEXT_COL: ["ambiguo", "ambiguo", "duplicado", "duplicado", "vazado", "ok treino"],
            LABEL_COL: [1, 2, 3, 3, 4, 5],
        }
    )
    test = pd.DataFrame({TEXT_COL: ["vazado", "ok teste "], LABEL_COL: [4, 1]})

    train, test, report = clean(train, test)

    assert sorted(train[TEXT_COL]) == ["duplicado", "ok treino", "vazado"]
    assert test[TEXT_COL].tolist() == ["ok teste"]  # espaços removidos
    assert report["ambiguous_texts"] == 1


def test_treino_com_amostra_pequena(model, sample):
    _, test = sample
    probabilities = model.predict_proba(test[TEXT_COL])
    assert set(model.predict(test[TEXT_COL])) <= {1, 2, 3, 4, 5}
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


def test_save_gera_modelo_e_metadados(models_dir):
    metadata = json.loads((models_dir / "model.json").read_text())
    assert (models_dir / "model.joblib").exists()
    assert (models_dir / f"model_{metadata['version']}.joblib").exists()
    assert {"version", "model", "f1_macro", "accuracy"} <= metadata.keys()


def test_paridade_sklearn_onnx(model, models_dir, sample):
    _, test = sample
    session = ort.InferenceSession(models_dir / "model.onnx", providers=["CPUExecutionProvider"])
    parity = check_parity(model, session, test[TEXT_COL].tolist())
    assert parity["label_agreement"] >= MIN_AGREEMENT
    assert parity["max_probability_diff"] <= MAX_PROBABILITY_DIFF


def test_nomes_das_classes_em_ordem():
    assert load_label_names() == [
        "neoplasms",
        "digestive system diseases",
        "nervous system diseases",
        "cardiovascular diseases",
        "general pathological conditions",
    ]
