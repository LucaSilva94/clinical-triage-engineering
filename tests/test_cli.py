"""Testes das funções main() (linha de comando), sempre em diretórios temporários."""

from __future__ import annotations

import shutil
import sys

import pytest

from clinical_triage_engineering import data, export_onnx, predict, train


def test_data_main_gera_dados_limpos(tmp_path):
    report = data.main(out_dir=tmp_path)
    assert report["final"] == {"train": 6607, "test": 1691}  # números do README
    for name in ("train.csv", "test.csv", "cleaning_report.json"):
        assert (tmp_path / name).exists()


def test_compare_avalia_os_candidatos(sample):
    # 30 textos por classe: a random forest com 5 folds é o teste mais lento
    train_df = sample[0].groupby(data.LABEL_COL).head(30)
    result = train.compare(train_df).set_index("model")
    assert list(result.index) == ["dummy", "logreg", "linear_svc", "random_forest"]
    # o baseline é o pior candidato
    assert result["f1_macro"].idxmin() == "dummy"


@pytest.fixture
def export_dir(tmp_path, models_dir, sample, monkeypatch):
    """Só o model.joblib, num diretório próprio, e o teste da amostra no lugar de data/processed."""
    shutil.copy(models_dir / "model.joblib", tmp_path)
    monkeypatch.setattr(export_onnx, "load_processed", lambda: sample)
    return tmp_path


def test_export_main_salva_onnx(export_dir):
    parity = export_onnx.main(export_dir)
    assert parity["max_probability_diff"] <= export_onnx.MAX_PROBABILITY_DIFF
    assert (export_dir / "model.onnx").exists()
    assert (export_dir / "onnx_parity.json").exists()


def test_export_main_nao_salva_se_divergir(export_dir, monkeypatch):
    monkeypatch.setattr(export_onnx, "MAX_PROBABILITY_DIFF", -1)  # qualquer diferença reprova
    with pytest.raises(SystemExit, match="diverge"):
        export_onnx.main(export_dir)
    assert not (export_dir / "model.onnx").exists()


def test_predict_main_classifica_texto(models_dir, monkeypatch, capsys):
    monkeypatch.setattr(predict, "MODELS_DIR", models_dir)
    monkeypatch.setattr(sys, "argv", ["predict", "Recurrent seizures and severe headache."])
    predict.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert all("%" in line for line in lines)


def test_predict_main_sem_modelo(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "MODELS_DIR", tmp_path)
    with pytest.raises(SystemExit, match="model.onnx"):
        predict.main()
