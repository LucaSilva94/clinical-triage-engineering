"""Fixtures compartilhadas.

Os testes não dependem de models/ (fora do git): treinam um modelo pequeno com
uma amostra do dataset e o exportam para ONNX num diretório temporário.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from clinical_triage_engineering.data import LABEL_COL, TEXT_COL, clean, load_raw
from clinical_triage_engineering.export_onnx import convert
from clinical_triage_engineering.train import build_pipeline, evaluate, save

SEED = 42


@pytest.fixture(scope="session")
def sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    """100 textos por classe no treino e 200 no teste, já limpos."""
    train, test, _ = load_raw()
    train, test, _ = clean(train, test)
    train = train.groupby(LABEL_COL).sample(100, random_state=SEED)
    return train, test.sample(200, random_state=SEED)


@pytest.fixture(scope="session")
def model(sample) -> Pipeline:
    train, _ = sample
    return build_pipeline().fit(train[TEXT_COL], train[LABEL_COL])


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory, model, sample):
    """Diretório com model.joblib, model.json e model.onnx, como o pipeline real gera."""
    path = tmp_path_factory.mktemp("models")
    save(model, evaluate(model, sample[1]), "logreg", models_dir=path)
    (path / "model.onnx").write_bytes(convert(model))
    return path
