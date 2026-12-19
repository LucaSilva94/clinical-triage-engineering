"""Carga e limpeza do Medical Abstracts TC Corpus.

O CSV original veio de um dataset multi-label: quando um resumo pertence a mais
de uma condição, o mesmo texto aparece repetido, uma linha por label, e as
cópias ficam espalhadas entre treino e teste. Para um classificador de classe
única isso é ruído puro (mesma entrada, respostas diferentes), então:

1. textos com mais de uma label (em treino + teste) são descartados;
2. duplicatas exatas são removidas dentro de cada split;
3. textos do teste que também estão no treino saem do teste (vazamento).

Uso:  uv run python -m clinical_triage_engineering.data
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = RAW_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TEXT_COL = "text"
LABEL_COL = "label"


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    """Lê os CSVs originais e padroniza os nomes das colunas para text/label."""
    rename = {"medical_abstract": TEXT_COL, "condition_label": LABEL_COL}
    train = pd.read_csv(raw_dir / "medical_tc_train.csv").rename(columns=rename)
    test = pd.read_csv(raw_dir / "medical_tc_test.csv").rename(columns=rename)
    labels = pd.read_csv(raw_dir / "medical_tc_labels.csv")
    label_names = dict(zip(labels["condition_label"], labels["condition_name"]))
    return train[[TEXT_COL, LABEL_COL]], test[[TEXT_COL, LABEL_COL]], label_names


def clean(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Aplica as 3 regras de limpeza e devolve (train, test, relatório com contagens)."""
    report: dict = {"raw": {"train": len(train), "test": len(test)}}

    train = train.assign(**{TEXT_COL: train[TEXT_COL].str.strip()})
    test = test.assign(**{TEXT_COL: test[TEXT_COL].str.strip()})

    # 1. ambiguidade é medida nos dois splits juntos: o mesmo texto pode ter
    #    uma label no treino e outra no teste
    both = pd.concat([train, test])
    n_labels = both.groupby(TEXT_COL)[LABEL_COL].nunique()
    ambiguous = set(n_labels[n_labels > 1].index)
    report["ambiguous_texts"] = len(ambiguous)
    train = train[~train[TEXT_COL].isin(ambiguous)]
    test = test[~test[TEXT_COL].isin(ambiguous)]
    report["after_ambiguous"] = {"train": len(train), "test": len(test)}

    # 2. duplicatas exatas (mesmo texto, mesma label)
    train = train.drop_duplicates(TEXT_COL)
    test = test.drop_duplicates(TEXT_COL)
    report["after_dedup"] = {"train": len(train), "test": len(test)}

    # 3. vazamento: o modelo não pode ser avaliado em textos que viu no treino
    test = test[~test[TEXT_COL].isin(set(train[TEXT_COL]))]
    report["final"] = {"train": len(train), "test": len(test)}

    for name, df in (("train", train), ("test", test)):
        dist = df[LABEL_COL].value_counts(normalize=True).sort_index().round(3)
        report[f"class_distribution_{name}"] = {int(k): float(v) for k, v in dist.items()}

    return train.reset_index(drop=True), test.reset_index(drop=True), report


def load_processed(processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(processed_dir / "train.csv"), pd.read_csv(processed_dir / "test.csv")


def main(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> dict:
    train, test, label_names = load_raw(raw_dir)
    train, test, report = clean(train, test)
    report["label_names"] = {int(k): v for k, v in label_names.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
