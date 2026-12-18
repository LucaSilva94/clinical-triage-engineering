"""Treino do classificador de condição médica (TF-IDF + modelo linear).

Uso:
    uv run python -m clinical_triage_engineering.train --compare       # compara candidatos (só treino)
    uv run python -m clinical_triage_engineering.train                 # treina, avalia no teste e salva
    uv run python -m clinical_triage_engineering.train --model linear_svc
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from clinical_triage_engineering.data import LABEL_COL, PROJECT_ROOT, TEXT_COL, load_processed

MODELS_DIR = PROJECT_ROOT / "models"
SEED = 42
DEFAULT_MODEL = "logreg"


def build_pipeline(name: str = DEFAULT_MODEL) -> Pipeline:
    """Vetorizador e classificador num objeto só: o mesmo pré-processamento vale no treino e na API."""
    classifiers = {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(class_weight="balanced", max_iter=1000),
        "linear_svc": LinearSVC(class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED
        ),
    }
    # Só unigramas e sem sublinear_tf: o skl2onnx converte essas duas opções de
    # forma diferente do sklearn (bigramas em volta de stopwords e log(1 + tf)).
    # Custo em F1 macro na validação cruzada: 0,792 -> 0,787, dentro do desvio.
    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 1),
        min_df=3,
        max_features=20_000,
        sublinear_tf=False,
    )
    return Pipeline([("tfidf", tfidf), ("clf", classifiers[name])])


def compare(train: pd.DataFrame) -> pd.DataFrame:
    """Validação cruzada de 5 folds usando apenas o treino."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name in ("dummy", "logreg", "linear_svc", "random_forest"):
        scores = cross_validate(
            build_pipeline(name), train[TEXT_COL], train[LABEL_COL], cv=cv, scoring=("f1_macro", "accuracy")
        )
        rows.append(
            {
                "model": name,
                "f1_macro": scores["test_f1_macro"].mean(),
                "f1_macro_std": scores["test_f1_macro"].std(),
                "accuracy": scores["test_accuracy"].mean(),
                "fit_s": scores["fit_time"].mean(),
            }
        )
    return pd.DataFrame(rows).round(3)


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict:
    y_true, y_pred = test[LABEL_COL], model.predict(test[TEXT_COL])
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "accuracy": accuracy_score(y_true, y_pred),
        "per_class": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def save(model: Pipeline, metrics: dict, name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Salva uma cópia versionada e atualiza model.joblib, o caminho fixo para a API."""
    models_dir.mkdir(parents=True, exist_ok=True)
    version = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    metadata = {"version": version, "model": name, **metrics}
    path = models_dir / f"model_{version}.joblib"
    for target in (path, models_dir / "model.joblib"):
        joblib.dump(model, target)
    for target in (path.with_suffix(".json"), models_dir / "model.json"):
        target.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="compara os candidatos e não salva nada")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=["logreg", "linear_svc", "random_forest"])
    args = parser.parse_args()

    train, test = load_processed()
    if args.compare:
        print(compare(train).to_string(index=False))
        return

    model = build_pipeline(args.model).fit(train[TEXT_COL], train[LABEL_COL])
    metrics = evaluate(model, test)
    path = save(model, metrics, args.model)

    print(f"modelo: {args.model} | vocabulario: {len(model['tfidf'].vocabulary_)}")
    print(f"F1 macro: {metrics['f1_macro']:.3f} | acuracia: {metrics['accuracy']:.3f}")
    per_class = {k: v for k, v in metrics["per_class"].items() if k.isdigit()}
    print(pd.DataFrame(per_class).T.round(3).to_string())
    print("matriz de confusao (linha = real, coluna = previsto):")
    print(pd.DataFrame(metrics["confusion_matrix"], index=model.classes_, columns=model.classes_).to_string())
    print(f"salvo em {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
