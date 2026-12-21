from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from clinical_triage_engineering import api
from clinical_triage_engineering.predict import load_label_names

TEXT = "Recurrent seizures and severe headache after a cerebral lesion."


@pytest.fixture(scope="module")
def client(models_dir):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "MODELS_DIR", models_dir)
        with TestClient(api.app) as client:  # o `with` executa o lifespan
            yield client


def test_health(client, models_dir):
    response = client.get("/health")
    version = json.loads((models_dir / "model.json").read_text())["version"]
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "versao_modelo": version}


def test_predict(client):
    response = client.post("/predict", json={"texto": TEXT})
    assert response.status_code == 200
    body = response.json()
    names = load_label_names()
    assert body["label"] in range(1, 6)
    assert body["condicao"] == names[body["label"] - 1]
    assert list(body["probabilidades"]) == names
    assert sum(body["probabilidades"].values()) == pytest.approx(1, abs=1e-3)
    # a condição retornada é a de maior probabilidade
    assert body["condicao"] == max(body["probabilidades"], key=body["probabilidades"].get)


@pytest.mark.parametrize(
    "payload",
    [{}, {"texto": ""}, {"texto": "   "}, {"texto": 123}, {"text": TEXT}],
    ids=["vazio", "texto-vazio", "so-espacos", "nao-string", "campo-errado"],
)
def test_predict_payload_invalido(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_api_nao_sobe_sem_modelo(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MODELS_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="model.onnx"):
        with TestClient(api.app):
            pass



def test_raiz_descreve_a_api(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "POST /predict" in response.json()["endpoints"]
